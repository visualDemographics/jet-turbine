"""Parametric FlowpathGeometry schema driving CAD, meshing, and rotordynamics (strict SI)."""

from __future__ import annotations

from pydantic import Field

from .common import StrictModel


class CompressorGeometry(StrictModel):
    """1D meanline and geometric parameters for centrifugal impeller + wedged diffuser."""

    r1_hub_m: float = Field(..., gt=0.0)
    r1_tip_m: float = Field(..., gt=0.0)
    r1_rms_m: float = Field(..., gt=0.0)
    r2_tip_m: float = Field(..., gt=0.0)
    b2_exit_m: float = Field(..., gt=0.0)
    axial_length_m: float = Field(..., gt=0.0)
    blade_axial_length_m: float = Field(..., gt=0.0)
    tip_clearance_m: float = Field(..., gt=0.0)
    z_main: int = Field(..., ge=4)
    z_splitter: int = Field(..., ge=0)
    beta1_tip_deg: float
    beta1_rms_deg: float
    beta2_backsweep_deg: float = Field(..., ge=0.0, le=60.0)
    alpha2_abs_deg: float
    slip_factor: float = Field(..., gt=0.5, lt=1.0)
    u2_tip_m_s: float = Field(..., gt=0.0)
    c1_axial_m_s: float = Field(..., gt=0.0)
    w1_tip_m_s: float = Field(..., gt=0.0)
    m1_rel_tip: float = Field(..., gt=0.0)
    m2_abs: float = Field(..., gt=0.0)
    c_theta2_m_s: float = Field(..., gt=0.0)
    c_r2_m_s: float = Field(..., gt=0.0)
    euler_work_j_per_kg: float = Field(..., gt=0.0)
    diffuser_r3_m: float = Field(..., gt=0.0)
    diffuser_r4_m: float = Field(..., gt=0.0)
    diffuser_b3_m: float = Field(..., gt=0.0)
    z_diffuser: int = Field(..., ge=6)
    z_deswirl: int = Field(..., ge=0)
    diffuser_cp_recovery: float = Field(..., gt=0.0, lt=1.0)
    stage_pr_predicted: float = Field(..., gt=1.0)
    stage_eta_is_predicted: float = Field(..., gt=0.4, lt=1.0)


class LinerHoleRow(StrictModel):
    """Single circumferential row of liner holes (SI)."""

    name: str
    wall: str = Field(..., pattern="^(inner|outer)$")
    axial_pos_m: float = Field(..., gt=0.0)
    count: int = Field(..., ge=1)
    diameter_m: float = Field(..., gt=0.0)

    @property
    def total_area_m2(self) -> float:
        import math

        return self.count * 0.25 * math.pi * self.diameter_m**2


class CombustorGeometry(StrictModel):
    """Annular reverse-flow vaporizing combustor liner geometry (SI)."""

    r_liner_in_m: float = Field(..., gt=0.0)
    r_liner_out_m: float = Field(..., gt=0.0)
    inner_length_m: float = Field(..., gt=0.0)
    outer_length_m: float = Field(..., gt=0.0)
    wall_thickness_m: float = Field(..., gt=0.0)
    n_vaporizer_tubes: int = Field(..., ge=4)
    vaporizer_od_m: float = Field(..., gt=0.0)
    vaporizer_length_m: float = Field(..., gt=0.0)
    vaporizer_pitch_r_m: float = Field(..., gt=0.0)
    hole_rows: list[LinerHoleRow] = Field(default_factory=list)
    primary_air_frac: float = Field(..., gt=0.0, lt=1.0)
    dilution_air_frac: float = Field(..., gt=0.0, lt=1.0)


class TurbineGeometry(StrictModel):
    """1D meanline and geometric parameters for single-stage uncooled axial turbine."""

    r_hub_m: float = Field(..., gt=0.0)
    r_mean_m: float = Field(..., gt=0.0)
    r_tip_m: float = Field(..., gt=0.0)
    blade_height_m: float = Field(..., gt=0.0)
    blade_chord_m: float = Field(..., gt=0.0)
    disk_thickness_m: float = Field(..., gt=0.0)
    tip_clearance_m: float = Field(..., gt=0.0)
    z_ngv: int = Field(..., ge=8)
    z_rotor: int = Field(..., ge=10)
    a4_throat_cycle_m2: float = Field(..., gt=0.0)
    a4_throat_geom_m2: float = Field(..., gt=0.0)
    u_mean_m_s: float = Field(..., gt=0.0)
    cx_m_s: float = Field(..., gt=0.0)
    alpha4_deg: float
    alpha5_deg: float
    beta4_deg: float
    beta5_deg: float
    m4_abs: float = Field(..., gt=0.0)
    m5_rel: float = Field(..., gt=0.0)
    stage_loading_psi: float = Field(..., gt=0.0)
    flow_coeff_phi: float = Field(..., gt=0.0)
    reaction: float
    zweifel_coeff: float = Field(..., gt=0.0)
    exit_swirl_deg: float = Field(..., ge=0.0)
    stage_eta_is_predicted: float = Field(..., gt=0.4, lt=1.0)


class NozzleAndCasingGeometry(StrictModel):
    """Exhaust nozzle, inner cone, outer casing, and shaft/tunnel envelopes (SI)."""

    casing_od_m: float = Field(..., gt=0.0)
    shroud_id_m: float = Field(..., gt=0.0)
    overall_length_m: float = Field(..., gt=0.0)
    nozzle_inlet_r_m: float = Field(..., gt=0.0)
    nozzle_exit_r_m: float = Field(..., gt=0.0)
    nozzle_length_m: float = Field(..., gt=0.0)
    exhaust_cone_base_r_m: float = Field(..., gt=0.0)
    exhaust_cone_tip_r_m: float = Field(..., gt=0.0)
    exhaust_cone_length_m: float = Field(..., gt=0.0)
    shaft_total_length_m: float = Field(..., gt=0.0)
    shaft_bearing_span_m: float = Field(..., gt=0.0)
    shaft_center_od_m: float = Field(..., gt=0.0)
    shaft_journal_od_m: float = Field(..., gt=0.0)
    shaft_front_overhang_m: float = Field(..., gt=0.0)
    shaft_rear_overhang_m: float = Field(..., gt=0.0)
    shaft_tunnel_length_m: float = Field(..., gt=0.0)
    shaft_tunnel_od_m: float = Field(..., gt=0.0)
    bearing_od_m: float = Field(..., gt=0.0)
    bearing_width_m: float = Field(..., gt=0.0)


class FlowpathGeometry(StrictModel):
    """Complete parametric flowpath & structural envelope driving CAD, mesh, and FEA."""

    compressor: CompressorGeometry
    combustor: CombustorGeometry
    turbine: TurbineGeometry
    nozzle_casing: NozzleAndCasingGeometry
