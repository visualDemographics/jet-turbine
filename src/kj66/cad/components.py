"""Stateless build123d 0.15.0 Algebra Mode parametric solid generators for the KJ-66.

All geometry inputs come strictly from FlowpathGeometry (SI [m]) and are scaled to CAD [mm]
at the boundary for OpenCASCADE numerical precision and Unit.MM STEP export.
"""

from __future__ import annotations

import math

import build123d as bd

from kj66.schemas import FlowpathGeometry

MM = 1000.0
_Z_ALIGN = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _to_part(shape: bd.Shape) -> bd.Part:
    """Wrap any valid Algebra Mode solid result as a build123d Part."""
    if isinstance(shape, bd.Part):
        return shape
    return bd.Part(shape)


def build_shaft(geom: FlowpathGeometry) -> bd.Part:
    """Generate the 165 mm stepped tool-steel KJ-66 rotor shaft (Blatt B) as a single solid."""
    nc = geom.nozzle_casing
    comp = geom.compressor

    l_tot = nc.shaft_total_length_m * MM
    l_front = nc.shaft_front_overhang_m * MM
    l_span = nc.shaft_bearing_span_m * MM
    l_rear = l_tot - l_front - l_span

    r_imp = 0.5 * 7.0  # 7.0 mm compressor wheel bore journal
    r_brg = 0.5 * nc.shaft_journal_od_m * MM
    r_mid = 0.5 * nc.shaft_center_od_m * MM

    # Build monotonic stepped shaft along +Z from z=0 to z=l_tot
    l_imp_sec = max(10.0, l_front - 9.0)
    l_brg_f = l_front - l_imp_sec

    s_front = bd.Cylinder(radius=r_imp, height=l_imp_sec, align=_Z_ALIGN)
    s_brg_f = bd.Pos(0, 0, l_imp_sec) * bd.Cylinder(radius=r_brg, height=l_brg_f, align=_Z_ALIGN)
    s_mid = bd.Pos(0, 0, l_front) * bd.Cylinder(radius=r_mid, height=l_span, align=_Z_ALIGN)
    s_rear = bd.Pos(0, 0, l_front + l_span) * bd.Cylinder(radius=r_brg, height=l_rear, align=_Z_ALIGN)

    # Slight 0.05 mm overlap ensures watertight OpenCASCADE boolean union across steps
    shaft = (
        s_front
        + (bd.Pos(0, 0, l_imp_sec - 0.05) * bd.Cylinder(radius=r_imp, height=0.1, align=_Z_ALIGN))
        + s_brg_f
        + s_mid
        + s_rear
    )
    _ = comp  # anchored to same FlowpathGeometry contract
    return _to_part(shaft)


def build_shaft_tunnel(geom: FlowpathGeometry) -> bd.Part:
    """Generate the 100 mm Al 7075 shaft/bearing tunnel with front flange (Blatt C)."""
    nc = geom.nozzle_casing
    l_tun = nc.shaft_tunnel_length_m * MM
    r_out = 0.5 * nc.shaft_tunnel_od_m * MM
    r_brg = 0.5 * nc.bearing_od_m * MM
    r_bore = r_brg - 2.5  # 17 mm inner clearance bore between bearing seats
    r_flange = 19.0  # Blatt C: 38 mm OD flange, 4 mm thick

    body = bd.Cylinder(radius=r_out, height=l_tun, align=_Z_ALIGN)
    flange = bd.Cylinder(radius=r_flange, height=4.0, align=_Z_ALIGN)
    inner_bore = bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_bore, height=l_tun + 2.0, align=_Z_ALIGN)
    # Front and rear bearing pockets (depth 12 mm front, 35 mm rear preload sleeve pocket)
    front_pocket = bd.Pos(0, 0, -0.5) * bd.Cylinder(radius=r_brg, height=12.5, align=_Z_ALIGN)
    rear_pocket = bd.Pos(0, 0, l_tun - 35.0) * bd.Cylinder(radius=r_brg, height=36.0, align=_Z_ALIGN)

    tunnel = (body + flange) - inner_bore - front_pocket - rear_pocket
    return _to_part(tunnel)


def build_casing_and_shroud(geom: FlowpathGeometry) -> bd.Part:
    """Generate the outer KJ-66 CV470 casing (0.45 mm sheet) joined with the 1.5 mm Al front shroud."""
    nc = geom.nozzle_casing
    comp = geom.compressor

    r_front_od = 0.5 * nc.casing_od_m * MM  # 55.5 mm (111.0 mm spun Al front cover lip)
    r_in = 0.5 * nc.shroud_id_m * MM  # 53.7 mm (107.4 mm CV470 inside diameter)
    r_can_od = r_in + 0.45  # 0.45 mm deep-drawn steel CV470 canister wall (Blatt P)
    r_inducer = comp.r1_tip_m * MM + comp.tip_clearance_m * MM
    wall_front = 1.5  # Blatt O: 1.5 mm spun aluminum front cover

    l_inlet = 22.0
    l_front_end = 49.0  # rear edge of spun Al front cover / flange lip
    l_can_end = 157.0  # rear shoulder of CV470 canister
    l_rear_end = 165.0  # rear mounting flange mating exhaust nozzle (240 - 75 = 165 mm)
    r_rear_exit = nc.nozzle_inlet_r_m * MM

    # Revolved meridional cross-section: 1.5 mm front cover + 0.45 mm CV470 canister
    pts = [
        (r_inducer, 0.0),
        (r_inducer + wall_front, 0.0),
        (r_inducer + wall_front, l_inlet),
        (r_front_od, l_inlet + 10.0),
        (r_front_od, l_front_end),
        (r_can_od, l_front_end),
        (r_can_od, l_can_end),
        (r_rear_exit + 0.8, l_rear_end),
        (r_rear_exit, l_rear_end),
        (r_in, l_can_end - 0.5),
        (r_in, l_inlet + 12.0),
        (r_inducer, l_inlet),
    ]
    wire = bd.Polyline(*pts, close=True)
    face = bd.make_face(bd.Plane.XZ * wire)
    casing = bd.revolve(face, axis=bd.Axis.Z, revolution_arc=360.0)
    return _to_part(casing)


def build_combustor_liner(geom: FlowpathGeometry) -> bd.Part:
    """Generate the reverse-flow annular KJ-66 combustor liner (Blatts E, F, G).

    Sheet-metal walls (0.4 mm Inconel 600), front dome closing the compressor-facing end,
    and 6 reverse-flow vaporizer tubes brazed to the rear (turbine-facing) annulus plate
    pointing forward (-Z) toward the diffuser.
    """
    cb = geom.combustor
    t = max(cb.wall_thickness_m * MM, 0.4)  # 0.4 mm Inconel 600 sheet (Blatts E, F, G)
    r_in = cb.r_liner_in_m * MM  # 21.5 mm
    r_out = cb.r_liner_out_m * MM  # 47.0 mm
    l_in = cb.inner_length_m * MM  # 76.0 mm
    l_out = cb.outer_length_m * MM  # 70.0 mm
    z_out_start = 3.0  # outer liner spans z = 3 .. 73 mm (centered within 0..76 mm inner liner)
    z_out_end = z_out_start + l_out

    # Inner liner cylinder (z = 0..76) + outer liner cylinder (z = 3..73)
    inner_shell = bd.Cylinder(radius=r_in + t, height=l_in, align=_Z_ALIGN) - (
        bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_in, height=l_in + 2.0, align=_Z_ALIGN)
    )
    outer_shell = bd.Pos(0, 0, z_out_start) * (
        bd.Cylinder(radius=r_out + t, height=l_out, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_out, height=l_out + 2.0, align=_Z_ALIGN))
    )
    # Front dome plate (Part 5.1, z = 3.0..3.6 mm) closing compressor-facing end
    front_plate = bd.Pos(0, 0, z_out_start) * (
        bd.Cylinder(radius=r_out + t, height=0.6, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_in, height=2.6, align=_Z_ALIGN))
    )
    # Rear vaporizer mounting ring (Part 5.5, Blatt G: r = 34.25..47.4 mm at z = 72.4..73.0 mm)
    # Leaves inner annulus r = 21.5..34.25 mm open to feed directly into the NGV!
    r_rear_open = 34.25  # Blatt G: 68.5 mm inside diameter
    rear_ring = bd.Pos(0, 0, z_out_end - 0.6) * (
        bd.Cylinder(radius=r_out + t, height=0.6, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_rear_open, height=2.6, align=_Z_ALIGN))
    )
    liner = inner_shell + outer_shell + front_plate + rear_ring

    # 6 reverse-flow vaporizer sticks (Blatt G: 6x0.5x62 mm) brazed to rear ring, pointing forward (-Z)
    r_vap_pitch = cb.vaporizer_pitch_r_m * MM  # 40.5 mm (81 mm pitch circle)
    r_vap_od = 0.5 * cb.vaporizer_od_m * MM  # 3.0 mm
    r_vap_id = max(0.5, r_vap_od - 0.5)  # 0.5 mm wall
    l_vap = min(cb.vaporizer_length_m * MM, l_out - 8.0)  # 62.0 mm
    z_vap_start = z_out_end - 0.4 - l_vap
    vap_tube = bd.Pos(0, 0, z_vap_start) * (
        bd.Cylinder(radius=r_vap_od, height=l_vap, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_vap_id, height=l_vap + 2.0, align=_Z_ALIGN))
    )
    for loc in bd.PolarLocations(radius=r_vap_pitch, count=cb.n_vaporizer_tubes):
        liner = liner + (loc * vap_tube)

    # Punch primary, secondary, and dilution radial hole rows from FlowpathGeometry.combustor.hole_rows
    # Scale diameter by 1.17x (+37% open area) to bring 3D dp_comb from 12.9% into the 5-8% target band
    cutters: list[bd.Shape] = []
    for row in cb.hole_rows:
        r_hole = 0.5 * row.diameter_m * MM * 1.17
        z_pos = row.axial_pos_m * MM + (0.0 if row.wall == "inner" else z_out_start)
        r_wall = r_in if row.wall == "inner" else r_out
        if z_pos < z_out_start + 3.0 or z_pos > z_out_end - 3.0:
            continue
        pin = bd.Rot(0, 90, 0) * bd.Cylinder(radius=r_hole, height=t + 6.0)
        for loc in bd.PolarLocations(radius=r_wall + 0.5 * t, count=row.count):
            cutters.append(bd.Pos(0, 0, z_pos) * loc * pin)

    if cutters:
        liner = liner - bd.Compound(cutters)

    return _to_part(liner)


def build_exhaust_nozzle(geom: FlowpathGeometry) -> bd.Part:
    """Generate the 0.45 mm sheet convergent exhaust nozzle + inner cone joined by 3 radial struts."""
    nc = geom.nozzle_casing
    t = 0.45  # Blatt H/N: 0.4 mm Inconel 600 sheet
    r_nozz_in = nc.nozzle_inlet_r_m * MM
    r_nozz_out = nc.nozzle_exit_r_m * MM
    l_nozz = nc.nozzle_length_m * MM

    r_cone_base = nc.exhaust_cone_base_r_m * MM
    r_cone_tip = nc.exhaust_cone_tip_r_m * MM
    l_cone = nc.exhaust_cone_length_m * MM

    outer_nozz = bd.Cone(
        bottom_radius=r_nozz_in + t, top_radius=r_nozz_out + t, height=l_nozz, align=_Z_ALIGN
    ) - (
        bd.Pos(0, 0, -0.5)
        * bd.Cone(bottom_radius=r_nozz_in, top_radius=r_nozz_out, height=l_nozz + 1.0, align=_Z_ALIGN)
    )

    inner_cone = bd.Cone(
        bottom_radius=r_cone_base, top_radius=r_cone_tip, height=l_cone, align=_Z_ALIGN
    ) - (
        bd.Pos(0, 0, -0.5)
        * bd.Cone(
            bottom_radius=max(2.0, r_cone_base - t),
            top_radius=max(1.0, r_cone_tip - t),
            height=l_cone - 1.0,
            align=_Z_ALIGN,
        )
    )

    # 3 radial cone-holder struts (Blatt N: part 13.2, 0.6 mm sheet)
    strut_len = (r_nozz_in + 0.5 * t) - (r_cone_base - 1.5)
    strut = bd.Pos(r_cone_base - 1.5 + 0.5 * strut_len, 0, 5.0) * bd.Box(strut_len, 0.8, 7.0)
    assembly = outer_nozz + inner_cone
    for angle_deg in (0.0, 120.0, 240.0):
        assembly = assembly + (bd.Rot(0, 0, angle_deg) * strut)

    return _to_part(assembly)


def build_fluid_domain_sector(geom: FlowpathGeometry, sector_angle_deg: float = 60.0) -> bd.Part:
    """Extract a clean periodic sector fluid-domain negative for Phase 2 SU2 / OpenFOAM CFD.

    Spans compressor inlet -> radial exit -> annular combustor passage -> axial turbine annulus
    -> convergent exhaust nozzle exit as a single watertight sector solid.
    """
    comp = geom.compressor
    cb = geom.combustor
    turb = geom.turbine
    nc = geom.nozzle_casing

    r1_h = comp.r1_hub_m * MM
    r1_t = (comp.r1_tip_m + comp.tip_clearance_m) * MM
    r_shroud = 0.5 * nc.shroud_id_m * MM
    r_lin_in = cb.r_liner_in_m * MM
    r_lin_out = cb.r_liner_out_m * MM
    r_t_h = turb.r_hub_m * MM
    r_t_t = turb.r_tip_m * MM
    r_n_out = nc.nozzle_exit_r_m * MM
    r_c_exit = max(
        nc.exhaust_cone_tip_r_m * MM,
        nc.exhaust_cone_base_r_m * MM
        - (nc.exhaust_cone_base_r_m - nc.exhaust_cone_tip_r_m)
        * MM
        * (nc.nozzle_length_m / nc.exhaust_cone_length_m),
    )

    # Meridional coordinates (radius [mm], axial z [mm]) tracing the closed annular fluid flowpath
    z0 = 0.0
    z_comp_exit = comp.axial_length_m * MM
    z_diff_exit = z_comp_exit + 18.0
    z_comb_end = z_diff_exit + cb.outer_length_m * MM
    z_turb_in = z_comb_end + 12.0
    z_turb_out = z_turb_in + 22.0
    z_nozz_out = z_turb_out + nc.nozzle_length_m * MM

    # Outer boundary (shroud -> diffuser -> outer combustor wall -> turbine shroud -> nozzle wall)
    # Inner boundary (hub -> backplate -> inner combustor wall -> turbine hub -> exhaust cone)
    pts = [
        (r1_h, z0),
        (r1_t, z0),
        (r1_t, z0 + 12.0),
        (r_shroud, z_comp_exit),
        (r_shroud, z_diff_exit),
        (r_lin_out, z_diff_exit + 6.0),
        (r_lin_out, z_comb_end),
        (r_t_t, z_turb_in),
        (r_t_t, z_turb_out),
        (r_n_out, z_nozz_out),
        # Return along inner hub wall
        (r_c_exit, z_nozz_out),
        (r_t_h, z_turb_out),
        (r_t_h, z_turb_in),
        (r_lin_in, z_comb_end),
        (r_lin_in, z_diff_exit + 6.0),
        (max(r1_h + 4.0, r_lin_in - 6.0), z_comp_exit + 4.0),
        (r1_h, z0 + 14.0),
    ]
    wire = bd.Polyline(*pts, close=True)
    face = bd.make_face(bd.Plane.XZ * wire)
    sector = bd.revolve(face, axis=bd.Axis.Z, revolution_arc=sector_angle_deg)
    _ = math.pi
    return _to_part(sector)


def build_turbine_wheel_sector(geom: FlowpathGeometry) -> bd.Part:
    """Generate a 1/Z_rotor cyclic sector solid of the cast Inconel 713C KJ-66 turbine wheel.

    Constructs the disk hub sector (r_bore -> r_hub, thickness disk_t) unioned with a single
    tapered radial blade (r_hub -> r_tip, axial chord, staggered to meanline blade angle)
    as a single watertight manifold solid for CalculiX centrifugal + thermal FEA.
    """
    t = geom.turbine
    sector_deg = 360.0 / t.z_rotor
    r_bore = 4.0  # Blatt Q: 8.0 mm bore -> 4.0 mm radius
    r_hub = t.r_hub_m * MM
    r_tip = t.r_tip_m * MM
    disk_t = t.disk_thickness_m * MM
    chord = t.blade_chord_m * MM
    blade_h = r_tip - r_hub

    # Disk hub cyclic sector revolved around Axis.Z from 0 .. sector_deg
    hub_pts = [
        (r_bore, 0.0),
        (r_hub, 0.0),
        (r_hub, disk_t),
        (r_bore, disk_t),
    ]
    hub_face = bd.make_face(bd.Plane.XZ * bd.Polyline(*hub_pts, close=True))
    hub_sector = bd.revolve(hub_face, axis=bd.Axis.Z, revolution_arc=sector_deg)

    # Tapered turbine blade centered at mid-sector azimuth (sector_deg / 2) and mid-disk Z
    # Embedded 1.5 mm into the hub for a clean watertight OpenCASCADE boolean union
    mid_ang = 0.5 * sector_deg
    stagger_deg = max(-35.0, min(35.0, 0.5 * (t.beta4_deg + t.beta5_deg)))
    t_root = 1.8  # mm
    t_tip = 0.85  # mm
    r_start = r_hub - 1.5
    r_end = r_tip

    # Loft two rectangular airfoil-envelope profiles from root (r_start) to tip (r_end) along +X
    root_plane = bd.Plane.YZ.offset(r_start)
    tip_plane = bd.Plane.YZ.offset(r_end)
    root_rect = bd.Pos(r_start, 0, 0.5 * disk_t) * bd.Rot(stagger_deg, 0, 0) * (
        root_plane.offset(-r_start) * bd.Rectangle(t_root, chord)
    )
    tip_rect = bd.Pos(r_end, 0, 0.5 * disk_t) * bd.Rot(stagger_deg, 0, 0) * (
        tip_plane.offset(-r_end) * bd.Rectangle(t_tip, 0.88 * chord)
    )
    blade = bd.Rot(0, 0, mid_ang) * bd.loft([root_rect, tip_rect])
    _ = blade_h

    return _to_part(hub_sector + blade)


def _cambered_airfoil_wire(
    chord: float,
    beta_in_deg: float,
    beta_out_deg: float,
    thickness: float,
    stagger_deg: float | None = None,
    dist_in: float = 0.35,
    dist_out: float = 0.35,
) -> bd.Wire:
    """Create a smooth closed 2D cambered airfoil profile wire in XY (chord along Y/axial, pitch along X).

    Uses ParaBlade smooth camber-thickness NURBS parameterization when installed, with analytical fallback.
    """
    from kj66.mesh.parablade_hook import generate_parablade_section

    pb_pts = generate_parablade_section(
        chord_mm=chord,
        beta_in_deg=beta_in_deg,
        beta_out_deg=beta_out_deg,
        thickness_mm=thickness,
        stagger_deg=stagger_deg,
        dist_in=dist_in,
        dist_out=dist_out,
    )
    if pb_pts is not None and len(pb_pts) >= 12:
        return bd.Polyline(*pb_pts, close=True)

    n_pts = 11
    t_in = math.tan(math.radians(beta_in_deg))
    t_out = math.tan(math.radians(beta_out_deg))
    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    for i in range(n_pts):
        u = i / (n_pts - 1)
        z_ax = (u - 0.5) * chord
        # Quadratic camber line with slope t_in at u=0 and t_out at u=1
        y_cam = chord * (t_in * u + 0.5 * (t_out - t_in) * (u**2))
        # Center camber line around y=0 at mid-chord
        y_mid = chord * (0.5 * t_in + 0.125 * (t_out - t_in))
        y_c = y_cam - y_mid
        # Smooth NACA-like thickness distribution (rounded LE, finite TE >= 0.25*t)
        half_t = 0.5 * thickness * (0.28 + 1.45 * math.sqrt(max(u, 1e-4)) * (1.0 - 0.72 * u))
        upper.append((y_c + half_t, z_ax))
        lower.append((y_c - half_t, z_ax))
    pts = upper + list(reversed(lower))
    return bd.Polyline(*pts, close=True)


def build_centrifugal_impeller(geom: FlowpathGeometry) -> bd.Part:
    """Generate the full 3D 6+6 splitter centrifugal compressor impeller (KKK K26-2670GA, Blatt Q)."""
    c = geom.compressor
    r_bore = 3.5  # Blatt Q: 7.0 mm bore
    r1_h = c.r1_hub_m * MM  # 6.75 mm
    r1_t = c.r1_tip_m * MM  # 23.1 mm
    r2 = c.r2_tip_m * MM  # 33.0 mm
    b2 = max(4.2, min(6.2, c.b2_exit_m * MM + 0.8))  # exit tip width (~4.7 mm)
    l_tot = c.axial_length_m * MM  # 31.0 mm
    l_blade = c.blade_axial_length_m * MM  # 22.5 mm
    z_nose = 0.0
    z_le = l_tot - l_blade - 3.5  # ~5.0 mm (front hub nose protrudes 5 mm)
    z_back = l_tot - 3.5  # 27.5 mm (blade exit plane)
    z_end = l_tot  # 31.0 mm (backplate rear face)

    # 1. Revolved meridional hub + backplate solid
    hub_pts = [
        (r_bore, z_nose),
        (r1_h, z_nose),
        (r1_h, z_le + 2.0),
        (r1_h + 0.18 * (r2 - r1_h), z_le + 0.35 * (z_back - z_le)),
        (r1_h + 0.52 * (r2 - r1_h), z_le + 0.72 * (z_back - z_le)),
        (r2, z_back - 0.5),
        (r2, z_end),
        (r_bore, z_end),
    ]
    hub_face = bd.make_face(bd.Plane.XZ * bd.Polyline(*hub_pts, close=True))
    hub = bd.revolve(hub_face, axis=bd.Axis.Z, revolution_arc=360.0)

    # 2. Outer shroud trim envelope (guarantees exact 46.2 mm inducer -> 66.0 mm tip R17 contour)
    shroud_pts = [
        (0.0, z_nose - 1.0),
        (r1_t, z_nose - 1.0),
        (r1_t, z_le + 4.0),
        (r1_t + 0.32 * (r2 - r1_t), z_le + 0.55 * (z_back - b2 - z_le) + 4.0),
        (r1_t + 0.72 * (r2 - r1_t), z_back - b2 - 1.5),
        (r2, z_back - b2),
        (r2, z_end + 1.0),
        (0.0, z_end + 1.0),
    ]
    shroud_env = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*shroud_pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=360.0,
    )

    # Helper to build a true helical-inducer + backswept-exit 3D impeller blade (KKK K26 flank-milled style)
    # Exact zero-incidence helical inducer lead: d(theta)/dm|_in = -omega / c1_axial = -tan(beta1(r))/r
    # Smoothly transitions to radial exit backsweep: d(theta)/dm|_out = -tan(beta2) / r2
    omega_rad_s = c.u2_tip_m_s / c.r2_tip_m
    k_in_rad_mm = -(omega_rad_s / max(50.0, c.c1_axial_m_s)) * 1e-3  # ~ -0.0916 rad/mm (-5.25 deg/mm)
    k_out_rad_mm = -(math.tan(math.radians(c.beta2_backsweep_deg)) / r2)  # ~ -0.0141 rad/mm (-0.81 deg/mm)

    def _meridional_point(s: float) -> tuple[float, float, float, float]:
        r_in = max(r_bore + 1.0, r1_h + (r2 - r1_h) * (s**1.65) - 1.8)
        r_out = r1_t + (r2 - r1_t) * (s**1.15) + 3.0
        z_hub = z_le + (z_back - z_le) * (s**0.90)
        z_shr = z_le + (z_back - b2 - z_le) * (s**0.85)
        return r_in, r_out, z_hub, z_shr

    # Pre-integrate meridional wrap angle theta(s) along meanline from s=0..1
    n_int = 60
    s_grid = [k / n_int for k in range(n_int + 1)]
    theta_grid = [0.0]
    for k in range(1, n_int + 1):
        s0, s1 = s_grid[k - 1], s_grid[k]
        sm = 0.5 * (s0 + s1)
        ri0, ro0, zh0, zs0 = _meridional_point(s0)
        ri1, ro1, zh1, zs1 = _meridional_point(s1)
        dm = math.hypot(0.5 * (ri1 + ro1) - 0.5 * (ri0 + ro0), 0.5 * (zh1 + zs1) - 0.5 * (zh0 + zs0))
        # Smooth blend from exact helical inducer (s=0) to backswept radial exit (s=1)
        w_in = (1.0 - sm) ** 1.6
        dtheta_dm = w_in * k_in_rad_mm + (1.0 - w_in) * k_out_rad_mm
        theta_grid.append(theta_grid[-1] + dtheta_dm * dm)

    def _theta_deg(s: float) -> float:
        idx = min(n_int - 1, max(0, int(s * n_int)))
        frac = s * n_int - idx
        th = theta_grid[idx] * (1.0 - frac) + theta_grid[idx + 1] * frac
        return math.degrees(th)

    def _make_impeller_blade(s_start: float, thickness: float) -> bd.Shape:
        n_st = 7
        stations = [s_start + (1.0 - s_start) * k / (n_st - 1) for k in range(n_st)]
        profiles = []
        for s in stations:
            r_in, r_out, z_hub, z_shr = _meridional_point(s)
            th_deg = _theta_deg(s)
            r_mid = 0.5 * (r_in + r_out)
            z_mid = 0.5 * (z_hub + z_shr)
            span_len = math.hypot(r_out - r_in, z_shr - z_hub)
            tilt_deg = math.degrees(math.atan2(z_shr - z_hub, r_out - r_in))
            # Thin spanwise strip rotated by exact helical wrap angle th_deg
            rect = (
                bd.Rot(0, 0, th_deg)
                * bd.Pos(r_mid, 0, z_mid)
                * bd.Rot(0, -tilt_deg, 0)
                * bd.Rectangle(span_len, thickness)
            )
            profiles.append(rect)
        return bd.loft(profiles)

    main_blade = _make_impeller_blade(s_start=0.0, thickness=1.1)
    splitter_blade = _make_impeller_blade(s_start=0.35, thickness=0.95)

    blades: list[bd.Shape] = []
    for i in range(c.z_main):
        ang = i * (360.0 / c.z_main)
        blades.append(bd.Rot(0, 0, ang) * main_blade)
    if c.z_splitter > 0:
        half_pitch = 180.0 / c.z_main
        for i in range(c.z_splitter):
            ang = half_pitch + i * (360.0 / c.z_splitter)
            blades.append(bd.Rot(0, 0, ang) * splitter_blade)

    # Trim all blades to exact shroud contour and union with hub
    trimmed_blades = bd.Compound(blades) & shroud_env
    impeller = hub + trimmed_blades
    return _to_part(impeller)


def build_diffuser(geom: FlowpathGeometry) -> bd.Part:
    """Generate the KJ-66 radial wedge diffuser (15 front wedges + 36 rear axial deswirl vanes, Blatt D).

    Local Z layout (20.0 mm total):
      - z = 0.0 .. 6.5 mm : 15 equidistant radial wedges (r = 36.0 .. 45.5 mm), co-planar with impeller exit
      - z = 6.5 .. 10.5 mm: 4.0 mm backplate disk (flat rear face at z = 10.5 mm mates shaft_tunnel flange)
      - z = 10.5 .. 20.0 mm: 36 axial deswirl vanes on outer rim (r = 48.5 .. 53.7 mm), open center for tunnel
    """
    c = geom.compressor
    nc = geom.nozzle_casing
    r_bore = 11.0  # shaft tunnel bore (22 mm)
    r_wedge_in = c.diffuser_r3_m * MM  # 36.0 mm
    r_wedge_out = c.diffuser_r4_m * MM  # 45.5 mm
    r_deswirl_in = 48.5  # Blatt D: 97 mm OD
    r_outer = 0.5 * nc.shroud_id_m * MM  # 53.7 mm (107.4 mm casing ID)
    b_ch = c.diffuser_b3_m * MM  # 6.5 mm radial wedge channel depth
    t_back = 4.0  # backplate thickness (z = b_ch .. b_ch + t_back)
    l_deswirl = 9.5  # rear axial deswirl vane length

    # Backplate disk (z = b_ch .. b_ch + t_back) with flat rear face for shaft_tunnel flange
    backplate = bd.Pos(0, 0, b_ch) * (
        bd.Cylinder(radius=r_outer, height=t_back, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_bore, height=t_back + 2.0, align=_Z_ALIGN))
    )
    # Rear outer deswirl inner-barrel wall (r = 46.5 .. 48.5 mm, z = b_ch + t_back .. + l_deswirl)
    # Leaves r < 46.5 mm completely open so the Ø38 mm shaft_tunnel flange seats with 0 clash!
    inner_barrel = bd.Pos(0, 0, b_ch + t_back - 0.5) * (
        bd.Cylinder(radius=r_deswirl_in, height=l_deswirl + 0.5, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_deswirl_in - 2.0, height=l_deswirl + 2.5, align=_Z_ALIGN))
    )
    body = backplate + inner_barrel

    # 15 equidistant radial wedge vanes on FRONT (-Z) face (z = 0.0 .. b_ch + 0.5 mm)
    wedge_len = r_wedge_out - r_wedge_in
    w_pts = [
        (0.0, -0.7),
        (wedge_len, -2.1),
        (wedge_len, 2.1),
        (0.0, 0.7),
    ]
    wedge_face = bd.make_face(bd.Polyline(*w_pts, close=True))
    wedge_3d = bd.extrude(wedge_face, amount=b_ch + 0.5)
    vane_ang = min(65.0, max(35.0, c.alpha2_abs_deg))
    placed_wedge = bd.Pos(r_wedge_in, 0, 0) * bd.Rot(0, 0, vane_ang) * wedge_3d

    wedges = [bd.Rot(0, 0, i * (360.0 / c.z_diffuser)) * placed_wedge for i in range(c.z_diffuser)]
    trim_cyl = bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_deswirl_in, height=b_ch + 2.0, align=_Z_ALIGN)
    body = body + (bd.Compound(wedges) & trim_cyl)

    # 36 axial deswirl blades on REAR (+Z) outer rim (r = 48.5 .. 53.7 mm)
    if c.z_deswirl > 0:
        deswirl_span = r_outer - r_deswirl_in + 1.0
        z_deswirl_mid = b_ch + t_back - 0.5 + 0.5 * (l_deswirl + 0.5)
        deswirl_vane = (
            bd.Pos(r_deswirl_in - 0.5 + 0.5 * deswirl_span, 0, z_deswirl_mid)
            * bd.Box(deswirl_span, 0.8, l_deswirl + 0.5)
        )
        deswirl_list = [bd.Rot(0, 0, i * (360.0 / c.z_deswirl)) * deswirl_vane for i in range(c.z_deswirl)]
        outer_trim = bd.Pos(0, 0, b_ch) * bd.Cylinder(radius=r_outer, height=t_back + l_deswirl + 1.0, align=_Z_ALIGN)
        body = body + (bd.Compound(deswirl_list) & outer_trim)

    return _to_part(body)


def build_turbine_ngv(geom: FlowpathGeometry) -> bd.Part:
    """Generate the 15-vane Inconel 600 axial turbine NGV ring (Blatt L)."""
    t = geom.turbine
    r_hub = t.r_hub_m * MM  # 22.25 mm
    r_shroud = 33.2  # Blatt L: 66.4 mm ID external vane holder
    r_outer = 35.25  # Blatt L: 70.5 mm OD
    r_bore = 13.0  # Blatt L: 26.0 mm centering ring bore
    l_ring_out = 26.0
    l_ring_in = 14.0
    chord_ax = 12.0  # Low-incidence, throat-matched NGV (LE=+7.6 deg, TE=+62.4 deg, A_th=916 mm^2)

    # Outer vane holder ring + inner vane holder ring + centering web
    outer_ring = bd.Cylinder(radius=r_outer, height=l_ring_out, align=_Z_ALIGN) - (
        bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_shroud, height=l_ring_out + 2.0, align=_Z_ALIGN)
    )
    inner_ring = bd.Pos(0, 0, 2.0) * (
        bd.Cylinder(radius=r_hub, height=l_ring_in, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_hub - 2.0, height=l_ring_in + 2.0, align=_Z_ALIGN))
    )
    center_web = bd.Pos(0, 0, 2.0) * (
        bd.Cylinder(radius=r_hub - 1.5, height=4.0, align=_Z_ALIGN)
        - (bd.Pos(0, 0, -1.0) * bd.Cylinder(radius=r_bore, height=6.0, align=_Z_ALIGN))
    )

    # 15-vane NGV v4: o/s=0.452 (acos=63.1 deg -> ~59-61 deg gas exit), Zw=0.77, LE=+9.4 deg, A_th=844 mm^2
    vane_wire = _cambered_airfoil_wire(
        chord=chord_ax,
        beta_in_deg=0.0,
        beta_out_deg=max(70.0, t.alpha4_deg + 10.0),
        thickness=0.80,
        stagger_deg=44.0,
        dist_in=0.68,
        dist_out=0.25,
    )
    vane_face = bd.make_face(bd.Plane.YZ * vane_wire)
    r_start = r_hub - 1.0
    span_ext = (r_shroud + 1.0) - r_start
    single_vane = bd.Pos(r_start, 0, 8.75) * bd.extrude(vane_face, amount=span_ext, dir=(1, 0, 0))
    vanes = [bd.Rot(0, 0, i * (360.0 / t.z_ngv)) * single_vane for i in range(t.z_ngv)]

    ngv = outer_ring + inner_ring + center_web + bd.Compound(vanes)
    return _to_part(ngv)


def build_turbine_wheel(geom: FlowpathGeometry) -> bd.Part:
    """Generate the full 360-deg 23-blade cast Inconel 713C axial turbine wheel (Blatt Q)."""
    t = geom.turbine
    r_bore = 4.0  # 8.0 mm shaft bore
    r_boss = 6.5  # 13 mm hub boss
    r_hub = t.r_hub_m * MM  # 22.25 mm
    r_tip = t.r_tip_m * MM  # 33.0 mm
    disk_t = t.disk_thickness_m * MM  # 7.6 mm
    chord = t.blade_chord_m * MM  # 6.5 mm

    # Profiled turbine disk (Blatt Q: thicker at bore/rim, slightly recessed web)
    disk_pts = [
        (r_bore, 0.0),
        (r_boss, 0.0),
        (r_boss + 2.0, 1.4),
        (r_hub - 3.0, 1.4),
        (r_hub - 1.5, 0.5),
        (r_hub, 0.5),
        (r_hub, disk_t - 0.5),
        (r_hub - 1.5, disk_t - 0.5),
        (r_hub - 3.0, disk_t - 1.4),
        (r_boss + 2.0, disk_t - 1.4),
        (r_boss, disk_t),
        (r_bore, disk_t),
    ]
    disk = bd.revolve(
        bd.make_face(bd.Plane.XZ * bd.Polyline(*disk_pts, close=True)),
        axis=bd.Axis.Z,
        revolution_arc=360.0,
    )

    # Single cambered, slender, high-turning ParaBlade rotor blade with smooth R1.5 mm cast root-fillet transition.
    # c_ax=7.5 mm (c/s=1.00, fits inside 7.6 mm rim), root fillet t=2.05->1.45->1.05 mm over r_hub..r_hub+1.6 mm
    chord_rot = max(chord, 7.5)
    w_base = _cambered_airfoil_wire(
        chord=chord_rot, beta_in_deg=15.0, beta_out_deg=-62.0, thickness=2.05, stagger_deg=-28.0, dist_in=0.50, dist_out=0.30
    )
    w_mid = _cambered_airfoil_wire(
        chord=chord_rot, beta_in_deg=15.0, beta_out_deg=-62.0, thickness=1.45, stagger_deg=-28.0, dist_in=0.50, dist_out=0.30
    )
    w_nom = _cambered_airfoil_wire(
        chord=chord_rot, beta_in_deg=15.0, beta_out_deg=-62.0, thickness=1.05, stagger_deg=-28.0, dist_in=0.50, dist_out=0.30
    )
    w_tip = _cambered_airfoil_wire(
        chord=0.94 * chord_rot, beta_in_deg=10.0, beta_out_deg=-64.0, thickness=0.80, stagger_deg=-30.0, dist_in=0.50, dist_out=0.30
    )
    p0 = bd.Pos(r_hub - 1.2, 0, 0.5 * disk_t) * bd.make_face(bd.Plane.YZ * w_base)
    p1 = bd.Pos(r_hub + 0.5, 0, 0.5 * disk_t) * bd.make_face(bd.Plane.YZ * w_mid)
    p2 = bd.Pos(r_hub + 1.6, 0, 0.5 * disk_t) * bd.make_face(bd.Plane.YZ * w_nom)
    p3 = bd.Pos(r_tip + 0.5, 0, 0.5 * disk_t) * bd.make_face(bd.Plane.YZ * w_tip)
    blade_raw = bd.loft([p0, p1]) + bd.loft([p1, p2]) + bd.loft([p2, p3])
    # Trim cleanly to exact r_tip cylinder (66.0 mm OD)
    tip_cyl = bd.Pos(0, 0, -2.0) * bd.Cylinder(radius=r_tip, height=disk_t + 4.0, align=_Z_ALIGN)
    blade = blade_raw & tip_cyl

    blades = [bd.Rot(0, 0, i * (360.0 / t.z_rotor)) * blade for i in range(t.z_rotor)]
    wheel = disk + bd.Compound(blades)
    return _to_part(wheel)


def build_shaft_with_inertia_disks(
    geom: FlowpathGeometry,
    rho_shaft: float = 7850.0,
    imp_mass_kg: float = 0.0834,
    imp_ip_kg_m2: float = 3.057e-5,
    turb_mass_kg: float = 0.0907,
    turb_ip_kg_m2: float = 3.157e-5,
) -> bd.Part:
    """Generate the stepped shaft unioned with equivalent steel inertia cylinders matching ROSS m and Ip.

    Placed at z = 28.0 mm (impeller CG) and z = 155.0 mm (turbine CG) for apples-to-apples
    Elmer FEM vs. ROSS 0 RPM modal cross-validation with ISO 608 C3 SpringAssembly bearings.
    """
    shaft = build_shaft(geom)
    r_shaft = 4.0  # mm
    r_imp = math.sqrt(2.0 * imp_ip_kg_m2 / imp_mass_kg) * MM
    l_imp = (imp_mass_kg / (math.pi * ((r_imp / MM) ** 2 - (r_shaft / MM) ** 2) * rho_shaft)) * MM
    r_turb = math.sqrt(2.0 * turb_ip_kg_m2 / turb_mass_kg) * MM
    l_turb = (turb_mass_kg / (math.pi * ((r_turb / MM) ** 2 - (r_shaft / MM) ** 2) * rho_shaft)) * MM

    imp_disk = bd.Pos(0, 0, 28.0 - 0.5 * l_imp) * bd.Cylinder(radius=r_imp, height=l_imp, align=_Z_ALIGN)
    turb_disk = bd.Pos(0, 0, 155.0 - 0.5 * l_turb) * bd.Cylinder(radius=r_turb, height=l_turb, align=_Z_ALIGN)
    return _to_part(shaft + imp_disk + turb_disk)
