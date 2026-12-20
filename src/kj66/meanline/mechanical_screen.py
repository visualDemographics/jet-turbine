"""Mechanical stress, AN^2, tip-speed, and rotor mass/inertia screening at 117,000 RPM."""

from __future__ import annotations

import math

from kj66.schemas import CompressorGeometry, EngineSpec, MechanicalEnvelope, TurbineGeometry


def run_mechanical_screen(
    spec: EngineSpec,
    comp_geom: CompressorGeometry,
    turb_geom: TurbineGeometry,
) -> MechanicalEnvelope:
    """Evaluate tip speed, AN^2, blade-root centrifugal stress, and disk inertias (SI)."""
    g = spec.geometry
    m = spec.materials
    rpm = spec.design_rpm
    omega = spec.design_omega_rad_s

    # 1. Compressor impeller tip speed & margin
    u2 = comp_geom.u2_tip_m_s
    u2_margin_pct = 100.0 * (m.max_impeller_tip_speed_m_s - u2) / m.max_impeller_tip_speed_m_s

    # 2. Axial turbine AN^2 and tapered-blade centrifugal root stress
    a_ann = math.pi * (turb_geom.r_tip_m**2 - turb_geom.r_hub_m**2)
    an2 = a_ann * (rpm**2)
    k_taper = 0.72  # typical cast KJ-66 tapered blade section factor (A_tip/A_root ~ 0.45)
    sigma_root_pa = (
        0.5
        * m.turbine_density_kg_m3
        * (omega**2)
        * (turb_geom.r_tip_m**2 - turb_geom.r_hub_m**2)
        * k_taper
    )
    safety_factor = m.turbine_allowable_root_stress_pa / sigma_root_pa

    # 3. Geometric mass & inertia estimates for Step 4 ROSS rotordynamics
    # Impeller (KKK K26-2670GA cast Al): backplate + conical hub + blades (~0.068 kg measured KJ-66)
    r_bore_c = 0.5 * g.impeller_bore_d_m
    r_hub_avg = 0.5 * (comp_geom.r1_hub_m + 0.72 * comp_geom.r2_tip_m)
    # Backplate disk (thickness ~3.5 mm) + tapered hub body + blades (~30% fill of swept volume)
    vol_backplate = math.pi * (comp_geom.r2_tip_m**2 - r_bore_c**2) * 0.0035
    vol_hub = (1.0 / 3.0) * math.pi * (comp_geom.axial_length_m - 0.0035) * (
        comp_geom.r1_hub_m**2 + comp_geom.r1_hub_m * r_hub_avg + r_hub_avg**2
    ) - math.pi * (r_bore_c**2) * (comp_geom.axial_length_m - 0.0035)
    vol_blades = 0.14 * math.pi * (comp_geom.r2_tip_m**2 - r_hub_avg**2) * comp_geom.blade_axial_length_m
    m_imp = m.impeller_density_kg_m3 * (vol_backplate + vol_hub + vol_blades)
    # Effective radius of gyration for centrifugal impeller ~ 0.58 * r2_tip
    k_gyr_imp = 0.58 * comp_geom.r2_tip_m
    ip_imp = m_imp * (k_gyr_imp**2)
    id_imp = 0.5 * ip_imp + m_imp * (comp_geom.axial_length_m**2) / 12.0

    # Turbine wheel (Cast Inconel 713C, Blatt Q: hub 44.5 mm, thickness 7.6 mm + 23 blades; ~0.115 kg)
    r_bore_t = 0.5 * g.turbine_bore_d_m
    vol_disk_t = math.pi * (turb_geom.r_hub_m**2 - r_bore_t**2) * (0.82 * g.turbine_disk_thickness_m)
    # 23 blades, average thickness ~1.3 mm, chord 6.5 mm, span 10.75 mm
    vol_blades_t = g.turbine_blades * 0.0013 * turb_geom.blade_chord_m * turb_geom.blade_height_m
    m_disk_t = m.turbine_density_kg_m3 * vol_disk_t
    m_blades_t = m.turbine_density_kg_m3 * vol_blades_t
    m_turb = m_disk_t + m_blades_t
    ip_turb = (
        0.5 * m_disk_t * (turb_geom.r_hub_m**2 + r_bore_t**2)
        + m_blades_t * (turb_geom.r_mean_m**2)
    )
    id_turb = 0.5 * ip_turb + m_turb * (g.turbine_disk_thickness_m**2) / 12.0

    # Stepped tool-steel shaft mass (Blatt B: 165 mm length, 87 mm center Ø14.5 + journals Ø8/Ø7)
    r_center = 0.5 * g.shaft_center_od_m
    r_jour = 0.5 * g.shaft_bearing_journal_d_m
    vol_shaft = (
        math.pi * (r_center**2) * (g.shaft_bearing_span_m - 0.015)
        + math.pi * (r_jour**2) * (g.shaft_total_length_m - (g.shaft_bearing_span_m - 0.015))
    )
    m_shaft = m.shaft_density_kg_m3 * vol_shaft

    return MechanicalEnvelope(
        design_rpm=rpm,
        overspeed_rpm=spec.off_design_rpm_max,
        impeller_tip_speed_m_s=u2,
        impeller_tip_speed_margin_pct=u2_margin_pct,
        turbine_an2_m2_rpm2=an2,
        turbine_annulus_area_m2=a_ann,
        blade_root_centrifugal_stress_pa=sigma_root_pa,
        blade_root_safety_factor=safety_factor,
        impeller_mass_kg=m_imp,
        impeller_ip_kg_m2=ip_imp,
        impeller_id_kg_m2=id_imp,
        turbine_mass_kg=m_turb,
        turbine_ip_kg_m2=ip_turb,
        turbine_id_kg_m2=id_turb,
        shaft_mass_kg=m_shaft,
    )
