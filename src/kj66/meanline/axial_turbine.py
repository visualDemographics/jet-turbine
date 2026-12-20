"""1D meanline velocity-triangle and loss sizing for the KJ-66 single-stage axial turbine."""

from __future__ import annotations

import math

from kj66.schemas import CycleResult, EngineSpec, StationID, TurbineGeometry


def size_axial_turbine(
    spec: EngineSpec,
    cycle: CycleResult,
) -> TurbineGeometry:
    """Compute 1D meanline velocity triangles, NGV throat match, Zweifel loading, and reaction."""
    st4 = cycle.stations[int(StationID.TURB_INLET)]
    st5 = cycle.stations[int(StationID.TURB_EXIT)]
    g = spec.geometry
    omega = spec.design_omega_rad_s

    r_hub = 0.5 * g.turbine_hub_d_m
    r_tip = 0.5 * g.turbine_tip_d_m
    r_mean = 0.5 * (r_hub + r_tip)
    blade_h = r_tip - r_hub
    u_mean = omega * r_mean

    # Annulus flow area and meanline axial velocity (from Station 4/5 mean gas density)
    a_ann = math.pi * (r_tip**2 - r_hub**2)
    cp_avg = 0.5 * (st4.cp_j_per_kg_k + st5.cp_j_per_kg_k)
    gamma_avg = 0.5 * (st4.gamma + st5.gamma)
    r_gas = cp_avg * (gamma_avg - 1.0) / gamma_avg

    # Stage specific work and loading coefficient psi = dh0 / U^2
    dh0_turb = cycle.w_turb_w / st4.mdot_kg_s
    psi = dh0_turb / (u_mean**2)

    # NGV exit flow angle alpha4 (anchored to blueprint 60 deg NGV, adjusted if choked area dictates)
    alpha4_rad = math.radians(g.ngv_exit_angle_deg)

    # Evaluate NGV exit static state assuming nozzle loss coeff Y_N ~ 0.08 (micro-scale sheet-metal NGV)
    # Solve for axial velocity Cx such that continuity holds at NGV exit (station 4b)
    # Using inter-stage static pressure ~ geometric mean of Pt4 and Ps5 (typical 25-40% reaction)
    rho_inter = 0.5 * (st4.rho_kg_m3 + st5.rho_kg_m3)
    cx = st4.mdot_kg_s / (rho_inter * a_ann * 0.94)  # 6% endwall/wake blockage
    phi = cx / u_mean

    # Iterate twice to refine NGV exit density & Mach number consistently with real gas properties
    for _ in range(5):
        c4_theta = cx * math.tan(alpha4_rad)
        c4_abs = math.hypot(cx, c4_theta)
        ts4_exit = max(400.0, st4.tt_k - 0.5 * (c4_abs**2) / cp_avg)
        # NGV total pressure loss ~ 4% of dynamic head
        pt4_exit = st4.pt_pa * (1.0 - 0.04 * (1.0 - (ts4_exit / st4.tt_k) ** (gamma_avg / (gamma_avg - 1.0))))
        ps4_exit = pt4_exit * (ts4_exit / st4.tt_k) ** (gamma_avg / (gamma_avg - 1.0))
        rho4_exit = ps4_exit / (r_gas * ts4_exit)
        cx_new = st4.mdot_kg_s / (rho4_exit * a_ann * 0.94)
        cx = 0.5 * cx + 0.5 * cx_new

    phi = cx / u_mean
    c4_theta = cx * math.tan(alpha4_rad)
    c4_abs = math.hypot(cx, c4_theta)
    ts4_exit = st4.tt_k - 0.5 * (c4_abs**2) / cp_avg
    a4_sound = math.sqrt(gamma_avg * r_gas * ts4_exit)
    m4_abs = c4_abs / a4_sound

    # Rotor velocity triangles from Euler turbine equation: dh0 = U_m * (C_theta4 - C_theta5)
    # (sign convention: positive tangential in direction of rotor rotation U_m)
    c5_theta = c4_theta - dh0_turb / u_mean
    alpha5_rad = math.atan2(c5_theta, cx)
    alpha5_deg = math.degrees(alpha5_rad)

    w4_theta = c4_theta - u_mean
    w5_theta = c5_theta - u_mean
    beta4_rad = math.atan2(w4_theta, cx)
    beta5_rad = math.atan2(w5_theta, cx)
    beta4_deg = math.degrees(beta4_rad)
    beta5_deg = math.degrees(beta5_rad)

    w5_abs = math.hypot(cx, w5_theta)
    a5_sound = math.sqrt(st5.gamma * r_gas * st5.ts_k)
    m5_rel = w5_abs / a5_sound

    # Kinematic degree of reaction (constant Cx meanline): R = 1 - (C_theta4 + C_theta5) / (2 * U_m)
    reaction = 1.0 - (c4_theta + c5_theta) / (2.0 * u_mean)

    # Zweifel tangential blade loading coefficient for the 23-blade rotor
    pitch_s = 2.0 * math.pi * r_mean / g.turbine_blades
    chord_ax = g.turbine_blade_chord_m
    zweifel = 2.0 * (pitch_s / chord_ax) * (math.cos(beta5_rad) ** 2) * abs(
        math.tan(beta4_rad) - math.tan(beta5_rad)
    )

    # Effective NGV geometric throat area: A4_geom = A_ann * cos(alpha4) * (1 - te_blockage)
    # Note: compares directly against Step 1 choked area A4_throat_cycle_m2
    te_blockage = g.ngv_vanes * 0.0007 / (2.0 * math.pi * r_mean * math.cos(alpha4_rad))
    a4_throat_geom = a_ann * math.cos(alpha4_rad) * (1.0 - te_blockage)

    # Soderberg profile + secondary + Reynolds + tip-clearance efficiency audit
    eps_ngv_deg = abs(g.ngv_exit_angle_deg)
    eps_rot_deg = abs(beta4_deg - beta5_deg)
    zeta_n = 0.04 + 0.06 * (eps_ngv_deg / 100.0) ** 2
    zeta_r = 0.04 + 0.06 * (eps_rot_deg / 100.0) ** 2
    # Aspect ratio correction
    ar_rot = blade_h / chord_ax
    zeta_r *= 1.0 + 0.25 / max(ar_rot, 0.5)
    # Soderberg low-Reynolds correction for 6.5 mm micro-turbine chord (Sutherland viscosity for hot gas)
    mu_gas = 1.716e-5 * ((st5.ts_k / 273.15) ** 1.5) * (273.15 + 110.4) / (st5.ts_k + 110.4)
    re_rotor = max(1.0e4, st5.rho_kg_m3 * w5_abs * chord_ax / mu_gas)
    re_factor = (1.0e5 / re_rotor) ** 0.25
    zeta_n *= re_factor
    zeta_r *= re_factor
    # Tip clearance loss (0.15 mm / 10.75 mm ~ 1.4% span) + trailing-edge thickness loss (~1.5% for cast micro blades)
    delta_eta_tip = 1.6 * (g.turbine_tip_clearance_m / blade_h) + 0.015
    loss_num = 0.5 * zeta_n * (c4_abs**2) + 0.5 * zeta_r * (w5_abs**2)
    eta_pred = max(0.65, min(0.92, dh0_turb / (dh0_turb + loss_num) - delta_eta_tip))

    return TurbineGeometry(
        r_hub_m=r_hub,
        r_mean_m=r_mean,
        r_tip_m=r_tip,
        blade_height_m=blade_h,
        blade_chord_m=chord_ax,
        disk_thickness_m=g.turbine_disk_thickness_m,
        tip_clearance_m=g.turbine_tip_clearance_m,
        z_ngv=g.ngv_vanes,
        z_rotor=g.turbine_blades,
        a4_throat_cycle_m2=cycle.a4_throat_m2,
        a4_throat_geom_m2=a4_throat_geom,
        u_mean_m_s=u_mean,
        cx_m_s=cx,
        alpha4_deg=g.ngv_exit_angle_deg,
        alpha5_deg=alpha5_deg,
        beta4_deg=beta4_deg,
        beta5_deg=beta5_deg,
        m4_abs=m4_abs,
        m5_rel=m5_rel,
        stage_loading_psi=psi,
        flow_coeff_phi=phi,
        reaction=reaction,
        zweifel_coeff=zweifel,
        exit_swirl_deg=abs(alpha5_deg),
        stage_eta_is_predicted=eta_pred,
    )
