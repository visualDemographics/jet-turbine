"""1D meanline sizing and speed-line map model for the KJ-66 centrifugal compressor stage."""

from __future__ import annotations

import math

import numpy as np

from kj66.schemas import (
    ComponentMaps,
    CompressorGeometry,
    CycleResult,
    EngineSpec,
    SpeedLine,
    StationID,
)


def _wiesner_slip_factor(z_main: int, z_splitter: int, backsweep_deg: float) -> float:
    """Wiesner (1967) slip factor with splitter effective blade count per Aungier / Van Eck."""
    z_eff = z_main + 0.85 * z_splitter
    beta_rad = math.radians(backsweep_deg)
    return 1.0 - math.sqrt(math.cos(beta_rad)) / (z_eff**0.7)


def size_centrifugal_compressor(
    spec: EngineSpec,
    cycle: CycleResult,
) -> tuple[CompressorGeometry, ComponentMaps]:
    """Size the KJ-66 centrifugal impeller + 15-wedge vaned diffuser from Station 2 & 3 states."""
    st2 = cycle.stations[int(StationID.COMP_INLET)]
    st3 = cycle.stations[int(StationID.COMP_EXIT)]
    g = spec.geometry
    omega = spec.design_omega_rad_s

    r1_hub = 0.5 * g.impeller_inlet_hub_d_m
    r1_tip = 0.5 * g.impeller_inlet_shroud_d_m
    r1_rms = math.sqrt(0.5 * (r1_hub**2 + r1_tip**2))
    r2_tip = 0.5 * g.impeller_tip_d_m

    # Inducer inlet velocity triangle (zero pre-whirl, axial inflow)
    a1_geom = math.pi * (r1_tip**2 - r1_hub**2)
    blockage_1 = 0.06  # blade leading-edge thickness + boundary-layer blockage
    c1_axial = st2.mdot_kg_s / (st2.rho_kg_m3 * a1_geom * (1.0 - blockage_1))
    u1_tip = omega * r1_tip
    u1_rms = omega * r1_rms
    w1_tip = math.hypot(c1_axial, u1_tip)
    beta1_tip_deg = math.degrees(math.atan2(u1_tip, c1_axial))
    beta1_rms_deg = math.degrees(math.atan2(u1_rms, c1_axial))

    r_air = st2.cp_j_per_kg_k * (st2.gamma - 1.0) / st2.gamma
    a2_sound = math.sqrt(st2.gamma * r_air * st2.ts_k)
    m1_rel_tip = w1_tip / a2_sound

    # Impeller exit kinematics & Wiesner slip
    u2_tip = omega * r2_tip
    beta2_deg = g.impeller_backsweep_deg
    beta2_rad = math.radians(beta2_deg)
    sigma = _wiesner_slip_factor(g.impeller_main_blades, g.impeller_splitter_blades, beta2_deg)

    # Required shaft work per unit mass from Step 1 cycle (accounting for micro-scale disk friction ~4%)
    dh0_cycle = cycle.w_comp_w / st2.mdot_kg_s
    disk_friction_factor = 0.04
    dh0_euler = dh0_cycle / (1.0 + disk_friction_factor)
    c_theta2 = dh0_euler / u2_tip

    # From backsweep triangle: C_theta2 = sigma * U2 - C_r2 * tan(beta2b)
    if beta2_deg > 1.0:
        c_r2 = (sigma * u2_tip - c_theta2) / math.tan(beta2_rad)
        # Keep radial exit flow coefficient physically bounded if backsweep is very small/large
        c_r2 = max(0.18 * u2_tip, min(0.45 * u2_tip, c_r2))
        c_theta2 = sigma * u2_tip - c_r2 * math.tan(beta2_rad)
        dh0_euler = u2_tip * c_theta2
    else:
        c_r2 = 0.28 * u2_tip

    c2_abs = math.hypot(c_theta2, c_r2)
    alpha2_abs_deg = math.degrees(math.atan2(c_theta2, c_r2))

    # Impeller exit thermodynamic state (isentropic impeller eff ~ 0.83 before diffuser losses)
    eta_imp = 0.83
    cp_avg = 0.5 * (st2.cp_j_per_kg_k + st3.cp_j_per_kg_k)
    gamma_avg = 0.5 * (st2.gamma + st3.gamma)
    tt2_exit = st2.tt_k + dh0_euler * (1.0 + disk_friction_factor) / cp_avg
    ts2_exit = tt2_exit - 0.5 * c2_abs**2 / cp_avg
    pt2_exit = st2.pt_pa * (1.0 + eta_imp * (tt2_exit - st2.tt_k) / st2.tt_k) ** (
        gamma_avg / (gamma_avg - 1.0)
    )
    ps2_exit = pt2_exit * (ts2_exit / tt2_exit) ** (gamma_avg / (gamma_avg - 1.0))
    rho2_exit = ps2_exit / (r_air * ts2_exit)
    a2_exit_sound = math.sqrt(gamma_avg * r_air * ts2_exit)
    m2_abs = c2_abs / a2_exit_sound

    # Required impeller exit tip width b2 (compare directly with 6.5 mm blueprint diffuser width)
    blockage_2 = 0.08
    b2_exit = st2.mdot_kg_s / (2.0 * math.pi * r2_tip * rho2_exit * c_r2 * (1.0 - blockage_2))

    # Vaned wedge diffuser (15 wedges, r3 -> r4) + axial deswirl recovery model
    r3_diff = 0.5 * g.diffuser_wedge_le_d_m
    r4_diff = 0.5 * g.diffuser_wedge_te_d_m
    b3_diff = g.diffuser_channel_width_m

    # Vaneless space + wedged diffuser static pressure recovery Cp ~ 0.58-0.66 for micro-scale Re
    area_ratio_diff = (r4_diff / r3_diff) * (b3_diff / max(b2_exit, 1e-4))
    cp_ideal = 1.0 - 1.0 / max(area_ratio_diff**2, 1.2)
    diffuser_cp = min(0.68, max(0.45, 0.72 * cp_ideal))

    # Total pressure loss across vaneless + wedged diffuser + deswirl bend (micro-scale tip clearance penalty)
    clearance_ratio = g.impeller_tip_clearance_m / max(b2_exit, 1e-4)
    delta_eta_clearance = 0.30 * clearance_ratio  # Jansen/Aungier tip-clearance efficiency penalty
    q2_dyn = pt2_exit - ps2_exit
    dp_diffuser = (1.0 - diffuser_cp) * 0.42 * q2_dyn
    pt3_pred = pt2_exit - dp_diffuser
    stage_pr_pred = pt3_pred / st2.pt_pa
    dh_is_pred = cp_avg * st2.tt_k * (stage_pr_pred ** ((gamma_avg - 1.0) / gamma_avg) - 1.0)
    stage_eta_pred = max(0.55, min(0.90, dh_is_pred / (dh0_euler * (1.0 + disk_friction_factor)) - 0.5 * delta_eta_clearance))

    comp_geom = CompressorGeometry(
        r1_hub_m=r1_hub,
        r1_tip_m=r1_tip,
        r1_rms_m=r1_rms,
        r2_tip_m=r2_tip,
        b2_exit_m=b2_exit,
        axial_length_m=g.impeller_axial_length_m,
        blade_axial_length_m=g.impeller_blade_axial_length_m,
        tip_clearance_m=g.impeller_tip_clearance_m,
        z_main=g.impeller_main_blades,
        z_splitter=g.impeller_splitter_blades,
        beta1_tip_deg=beta1_tip_deg,
        beta1_rms_deg=beta1_rms_deg,
        beta2_backsweep_deg=beta2_deg,
        alpha2_abs_deg=alpha2_abs_deg,
        slip_factor=sigma,
        u2_tip_m_s=u2_tip,
        c1_axial_m_s=c1_axial,
        w1_tip_m_s=w1_tip,
        m1_rel_tip=m1_rel_tip,
        m2_abs=m2_abs,
        c_theta2_m_s=c_theta2,
        c_r2_m_s=c_r2,
        euler_work_j_per_kg=dh0_euler,
        diffuser_r3_m=r3_diff,
        diffuser_r4_m=r4_diff,
        diffuser_b3_m=b3_diff,
        z_diffuser=g.diffuser_vanes,
        z_deswirl=g.diffuser_deswirl_vanes,
        diffuser_cp_recovery=diffuser_cp,
        stage_pr_predicted=stage_pr_pred,
        stage_eta_is_predicted=stage_eta_pred,
    )

    # Generate 1D meanline compressor speed lines (seeded for cycle/map feedback until Phase 2 SU2 CFD)
    speed_lines: list[SpeedLine] = []
    for rpm in [80000.0, 90000.0, 100000.0, 110000.0, 117000.0, 120000.0]:
        nc = rpm / spec.design_rpm
        mdot_peak = st2.mdot_kg_s * (nc**1.25)
        mdot_grid = np.linspace(0.75 * mdot_peak, 1.18 * mdot_peak, 7)
        pr_peak = (1.0 + (stage_pr_pred ** ((gamma_avg - 1.0) / gamma_avg) - 1.0) * (nc**2)) ** (
            gamma_avg / (gamma_avg - 1.0)
        )
        eta_peak = stage_eta_pred * (1.0 - 0.10 * (nc - 1.0) ** 2)
        pr_list = []
        eta_list = []
        for m in mdot_grid:
            phi_rel = (m - mdot_peak) / mdot_peak
            # Backswept centrifugal characteristic: negative slope toward choke
            pr_val = max(1.05, pr_peak * (1.0 - 0.14 * phi_rel - 0.55 * max(0.0, phi_rel) ** 2))
            eta_val = max(0.45, eta_peak * (1.0 - 1.35 * (phi_rel**2)))
            pr_list.append(float(pr_val))
            eta_list.append(float(eta_val))
        speed_lines.append(
            SpeedLine(
                nc_frac=nc,
                rpm=rpm,
                mdot_corr_kg_s=[float(x) for x in mdot_grid],
                pr=pr_list,
                eta_is=eta_list,
            )
        )

    maps = ComponentMaps(source="1d_meanline", compressor_lines=speed_lines)
    return comp_geom, maps
