"""ComponentMaps, RotordynamicsResult, and MechanicalEnvelope schemas (strict SI)."""

from __future__ import annotations

from pydantic import Field

from .common import StrictModel


class SpeedLine(StrictModel):
    """Single corrected-speed characteristic line for a compressor or turbine map."""

    nc_frac: float = Field(..., gt=0.0, description="Fraction of design corrected speed [-]")
    rpm: float = Field(..., gt=0.0)
    mdot_corr_kg_s: list[float]
    pr: list[float]
    eta_is: list[float]


class ComponentMaps(StrictModel):
    """Compressor and turbine speed-line maps (meanline-seeded or Phase 2 SU2 CFD-updated)."""

    source: str = Field("1d_meanline", description="Origin of map data: 1d_meanline or su2_cfd")
    compressor_lines: list[SpeedLine] = Field(default_factory=list)
    turbine_lines: list[SpeedLine] = Field(default_factory=list)


class RotordynamicsResult(StrictModel):
    """ROSS rotordynamics critical speed and Campbell diagram summary (SI / RPM)."""

    bearing_stiffness_n_m: float = Field(..., gt=0.0)
    bearing_damping_n_s_m: float = Field(..., ge=0.0)
    design_rpm: float = Field(..., gt=0.0)
    forward_critical_speeds_rpm: list[float] = Field(default_factory=list)
    backward_critical_speeds_rpm: list[float] = Field(default_factory=list)
    nearest_critical_rpm: float | None = None
    separation_margin_pct: float = Field(..., ge=0.0)
    meets_margin_requirement: bool
    campbell_speeds_rpm: list[float] = Field(default_factory=list)
    campbell_forward_freqs_hz: list[list[float]] = Field(default_factory=list)
    stiffness_sweep_summary: list[dict[str, float]] = Field(default_factory=list)


class MechanicalEnvelope(StrictModel):
    """Aero-mechanical stress, inertia, and rotordynamic envelope at design speed (SI)."""

    design_rpm: float = Field(..., gt=0.0)
    overspeed_rpm: float = Field(..., gt=0.0)
    impeller_tip_speed_m_s: float = Field(..., gt=0.0)
    impeller_tip_speed_margin_pct: float
    turbine_an2_m2_rpm2: float = Field(..., gt=0.0)
    turbine_annulus_area_m2: float = Field(..., gt=0.0)
    blade_root_centrifugal_stress_pa: float = Field(..., gt=0.0)
    blade_root_safety_factor: float = Field(..., gt=0.0)
    impeller_mass_kg: float = Field(..., gt=0.0)
    impeller_ip_kg_m2: float = Field(..., gt=0.0)
    impeller_id_kg_m2: float = Field(..., gt=0.0)
    turbine_mass_kg: float = Field(..., gt=0.0)
    turbine_ip_kg_m2: float = Field(..., gt=0.0)
    turbine_id_kg_m2: float = Field(..., gt=0.0)
    shaft_mass_kg: float = Field(..., gt=0.0)
    rotordynamics: RotordynamicsResult | None = None
