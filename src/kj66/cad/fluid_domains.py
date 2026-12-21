"""Periodic bladed & combustor fluid-domain negative extractors for Phase 2 SU2 & OpenFOAM CFD.

Each generator subtracts the authentic 3D KJ-66 solid (impeller, NGV, turbine wheel, or
reverse-flow combustor liner) from its corresponding periodic annular flowpath sector,
yielding a single watertight manifold fluid solid ready for Gmsh SI-meter meshing.
"""

from __future__ import annotations

import build123d as bd

from kj66.schemas import FlowpathGeometry

from .components import (
    MM,
    build_centrifugal_impeller,
    build_combustor_liner,
    build_turbine_ngv,
    build_turbine_wheel,
)


def _largest_solid(shape: bd.Shape) -> bd.Part:
    """Return the primary contiguous fluid solid as a build123d Part."""
    solids = shape.solids()
    if not solids:
        raise ValueError("Boolean subtraction produced 0 fluid solids")
    if len(solids) == 1:
        return bd.Part(children=[solids[0]])
    # Discard any tiny disconnected sliver artifacts if present; verify main fluid domain dominates (>98%)
    solids_sorted = sorted(solids, key=lambda s: s.volume, reverse=True)
    main_vol = solids_sorted[0].volume
    tot_vol = sum(s.volume for s in solids_sorted)
    if main_vol / max(tot_vol, 1e-9) < 0.98:
        raise ValueError(
            f"Fluid extraction fragmented into {len(solids)} significant solids "
            f"(largest share={main_vol/tot_vol:.2%})"
        )
    return bd.Part(children=[solids_sorted[0]])


def build_fluid_impeller_sector(
    geom: FlowpathGeometry,
    impeller: bd.Part | None = None,
) -> bd.Part:
    """Extract the 60-deg (1/6) rotating centrifugal impeller fluid passage (1 main + 1 splitter blade)."""
    c = geom.compressor
    sector_deg = 360.0 / c.z_main  # 60.0 deg
    r1_h = c.r1_hub_m * MM  # 6.75 mm
    r1_t = (c.r1_tip_m + c.tip_clearance_m) * MM  # 23.3 mm (includes 0.2 mm tip clearance)
    r2 = c.r2_tip_m * MM  # 33.0 mm
    r_out = c.diffuser_r3_m * MM  # 36.0 mm (vaneless exit boundary)
    b2 = max(4.2, min(6.2, c.b2_exit_m * MM + 0.8))
    l_tot = c.axial_length_m * MM  # 31.0 mm
    l_blade = c.blade_axial_length_m * MM
    z_le = l_tot - l_blade - 3.5
    z_back = l_tot - 3.5  # 27.5 mm

    # Revolved 60-deg impeller flowpath envelope (with 10 mm upstream inlet extension)
    # Offset shroud by 0.6 mm to avoid razor-thin grazing tangents during Gmsh 3D meshing
    pts = [
        (r1_h, -10.0),
        (r1_t + 0.6, -10.0),
        (r1_t + 0.6, z_le + 4.0),
        (r1_t + 0.6 + 0.32 * (r2 - r1_t), z_le + 0.55 * (z_back - b2 - z_le) + 3.4),
        (r1_t + 0.6 + 0.72 * (r2 - r1_t), z_back - b2 - 2.1),
        (r2, z_back - b2 - 0.8),
        (r_out, z_back - b2 - 0.8),
        (r_out, z_back),
        (r2, z_back),
        (r1_h + 0.52 * (r2 - r1_h), z_le + 0.72 * (z_back - z_le)),
        (r1_h + 0.18 * (r2 - r1_h), z_le + 0.35 * (z_back - z_le)),
        (r1_h, z_le + 2.0),
    ]
    env = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=sector_deg,
    )
    imp = impeller if impeller is not None else build_centrifugal_impeller(geom)
    # Rotate impeller by 35 deg so both periodic cut planes remain single unsplit faces
    imp_rot = bd.Rot(0, 0, 35.0) * imp
    return _largest_solid(env - imp_rot)


def build_fluid_ngv_sector(
    geom: FlowpathGeometry,
    ngv: bd.Part | None = None,
) -> bd.Part:
    """Extract the 24-deg (1/15) stationary NGV fluid passage containing 1 cambered 60-deg vane."""
    t = geom.turbine
    sector_deg = 360.0 / t.z_ngv  # 24.0 deg
    r_hub = t.r_hub_m * MM  # 22.25 mm
    r_shroud = 33.2  # 66.4 mm NGV shroud ID

    # Annular sector spanning z = -4 .. 22 mm around the vane (vane sits at z = 4..14 mm in local NGV frame)
    pts = [
        (r_hub, -4.0),
        (r_shroud, -4.0),
        (r_shroud, 22.0),
        (r_hub, 22.0),
    ]
    env = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=sector_deg,
    )
    ngv_part = ngv if ngv is not None else build_turbine_ngv(geom)
    # 0.15 * sector_deg gives symmetric 3-face PERIODIC_1/PERIODIC_2 cuts for 1-to-1 conformal Gmsh setPeriodic
    ngv_rot = bd.Rot(0, 0, 0.15 * sector_deg) * ngv_part
    return _largest_solid(env - ngv_rot)


def build_fluid_turbine_rotor_sector(
    geom: FlowpathGeometry,
    wheel: bd.Part | None = None,
) -> bd.Part:
    """Extract the 15.65-deg (1/23) rotating axial turbine fluid passage with 0.2 mm tip clearance."""
    t = geom.turbine
    sector_deg = 360.0 / t.z_rotor  # 15.652 deg
    r_hub = t.r_hub_m * MM  # 22.25 mm
    r_shroud = 33.2  # 66.4 mm shroud ID (gives 0.2 mm radial tip clearance over 66.0 mm wheel)
    disk_t = t.disk_thickness_m * MM  # 7.6 mm

    pts = [
        (r_hub, -6.0),
        (r_shroud, -6.0),
        (r_shroud, disk_t + 8.0),
        (r_hub, disk_t + 8.0),
    ]
    env = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=sector_deg,
    )
    wh = wheel if wheel is not None else build_turbine_wheel(geom)
    # 0.65 * sector_deg centers the cambered blade cleanly between theta=0 and theta=sector_deg
    # so both PERIODIC_1 and PERIODIC_2 remain single unsplit planar faces for conformal Gmsh periodicity
    wh_rot = bd.Rot(0, 0, 0.65 * sector_deg) * wh
    return _largest_solid(env - wh_rot)


def build_fluid_turbine_rotor_shrouded_sector(
    geom: FlowpathGeometry,
    wheel: bd.Part | None = None,
) -> bd.Part:
    """Zero-clearance shrouded rotor sector (r_shroud = r_tip = 33.0 mm) for V&V rothalpy verification."""
    t = geom.turbine
    sector_deg = 360.0 / t.z_rotor
    r_hub = t.r_hub_m * MM
    r_shroud = t.r_tip_m * MM  # 33.0 mm exact tip radius -> 0.0 mm clearance
    disk_t = t.disk_thickness_m * MM
    pts = [(r_hub, -6.0), (r_shroud, -6.0), (r_shroud, disk_t + 8.0), (r_hub, disk_t + 8.0)]
    env = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=sector_deg,
    )
    wh = wheel if wheel is not None else build_turbine_wheel(geom)
    wh_rot = bd.Rot(0, 0, 0.65 * sector_deg) * wh
    return _largest_solid(env - wh_rot)


def build_fluid_combustor_sector(
    geom: FlowpathGeometry,
    liner: bd.Part | None = None,
) -> bd.Part:
    """Extract the 60-deg (1/6) annular combustor fluid volume minus liner, holes & 1 vaporizer stick.

    Seals the rear of both inner and outer cooling annuli against the NGV mounting flanges
    so 100% of compressor air enters the liner via the 144 holes and exits through the NGV throat.
    """
    cb = geom.combustor
    nc = geom.nozzle_casing
    tb = geom.turbine
    sector_deg = 360.0 / cb.n_vaporizer_tubes  # 60.0 deg
    r_inner_wall = 0.5 * nc.shaft_tunnel_od_m * MM  # 13.0 mm shaft tunnel OD
    r_outer_wall = 0.5 * nc.shroud_id_m * MM  # 53.7 mm CV470 casing ID
    r_lin_in_out = cb.r_liner_in_m * MM + max(cb.wall_thickness_m * MM, 0.4)  # 21.9 mm
    r_lin_out = cb.r_liner_out_m * MM  # 47.0 mm
    r_ngv_hub = tb.r_hub_m * MM  # 22.25 mm
    r_ngv_tip = tb.r_tip_m * MM  # 33.0 mm
    l_in = cb.inner_length_m * MM  # 76.0 mm
    z_out_end = 3.0 + cb.outer_length_m * MM  # 73.0 mm
    z_exit = l_in + 4.0  # 80.0 mm

    pts = [
        (r_inner_wall, -4.0),
        (r_outer_wall, -4.0),
        (r_outer_wall, z_out_end),
        (r_lin_out, z_out_end),
        (r_ngv_tip, z_exit),
        (r_ngv_hub, z_exit),
        (r_lin_in_out, l_in),
        (r_inner_wall, l_in),
    ]
    env = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=sector_deg,
    )
    lin = liner if liner is not None else build_combustor_liner(geom)
    # Rotate liner by 30 deg so the vaporizer stick sits centered in the 60-deg sector (not split on cut plane)
    lin_rot = bd.Rot(0, 0, 0.5 * sector_deg) * lin
    return _largest_solid(env - lin_rot)
