"""Thermodynamic station state and 0D cycle result schemas (strict SI units)."""

from __future__ import annotations

from pydantic import Field

from .common import StationID, StrictModel


class StationState(StrictModel):
    """Thermodynamic and gas-dynamic state at a single propulsion station (SI)."""

    station_id: StationID
    name: str
    pt_pa: float = Field(..., gt=0.0, description="Total pressure [Pa]")
    tt_k: float = Field(..., gt=0.0, description="Total temperature [K]")
    ps_pa: float = Field(..., gt=0.0, description="Static pressure [Pa]")
    ts_k: float = Field(..., gt=0.0, description="Static temperature [K]")
    mdot_kg_s: float = Field(..., ge=0.0, description="Mass flow rate [kg/s]")
    mach: float = Field(..., ge=0.0, lt=5.0, description="Local flow Mach number [-]")
    area_m2: float = Field(..., ge=0.0, description="Cross-sectional flow area [m^2]")
    velocity_m_s: float = Field(..., ge=0.0, description="Bulk flow velocity [m/s]")
    rho_kg_m3: float = Field(..., gt=0.0, description="Static gas density [kg/m^3]")
    cp_j_per_kg_k: float = Field(..., gt=500.0, lt=5000.0, description="Specific heat cp [J/(kg*K)]")
    gamma: float = Field(..., gt=1.05, lt=1.7, description="Ratio of specific heats [-]")
    far: float = Field(0.0, ge=0.0, lt=0.2, description="Fuel-to-air mass ratio [-]")
    composition: dict[str, float] = Field(
        default_factory=dict, description="Major species mole or mass fractions"
    )


class ConservationResiduals(StrictModel):
    """Explicit physics closure residuals (never hidden or fudged)."""

    max_mass_rel_err: float = Field(..., ge=0.0, description="Max relative mass conservation error across stations")
    shaft_power_rel_err: float = Field(..., ge=0.0, description="|W_turb*eta_mech - W_comp| / W_comp")
    thermo_crosscheck_cp_rel_err: float = Field(
        0.0, ge=0.0, description="Max relative cp discrepancy vs CoolProp/Cantera cross-check"
    )
    thermo_crosscheck_dh_rel_err: float = Field(
        0.0, ge=0.0, description="Max relative enthalpy-change discrepancy vs CoolProp/Cantera cross-check"
    )


class CycleResult(StrictModel):
    """Complete 0D steady Brayton cycle solution at a single operating point (SI)."""

    design_point: bool
    rpm: float = Field(..., gt=0.0)
    opr: float = Field(..., gt=1.0)
    stations: dict[int, StationState]
    net_thrust_n: float
    gross_thrust_n: float
    ram_drag_n: float = Field(0.0, ge=0.0)
    mdot_air_kg_s: float = Field(..., gt=0.0)
    mdot_fuel_kg_s: float = Field(..., ge=0.0)
    fuel_flow_ml_min: float = Field(..., ge=0.0)
    tsfc_kg_per_n_s: float = Field(..., ge=0.0)
    w_comp_w: float = Field(..., ge=0.0)
    w_turb_w: float = Field(..., ge=0.0)
    eta_thermal: float = Field(..., ge=0.0, le=1.0)
    eta_propulsive: float = Field(..., ge=0.0, le=1.0)
    a4_throat_m2: float = Field(..., gt=0.0, description="Choked turbine NGV effective throat area [m^2]")
    nozzle_exit_area_m2: float = Field(..., gt=0.0, description="Convergent nozzle geometric exit area [m^2]")
    residuals: ConservationResiduals


class CombustorScreeningResult(StrictModel):
    """Step 3 Cantera 0D/1D annular combustor screening output (SI)."""

    mechanism: str
    fuel_species: str
    pt3_pa: float = Field(..., gt=0.0)
    tt3_k: float = Field(..., gt=0.0)
    mdot_air_kg_s: float = Field(..., gt=0.0)
    mdot_fuel_kg_s: float = Field(..., gt=0.0)
    far_global: float = Field(..., gt=0.0)
    far_stoich: float = Field(..., gt=0.0)
    phi_global: float = Field(..., gt=0.0)
    phi_primary: float = Field(..., gt=0.0)
    primary_air_frac: float = Field(..., gt=0.0, lt=1.0)
    dilution_air_frac: float = Field(..., gt=0.0, lt=1.0)
    t_ad_primary_k: float = Field(..., gt=1000.0)
    t_eq_global_k: float = Field(..., gt=500.0)
    t_mix_exit_k: float = Field(..., gt=500.0)
    target_tt4_k: float = Field(..., gt=500.0)
    psr_residence_time_s: float = Field(..., gt=0.0)
    liner_hole_area_total_m2: float = Field(..., gt=0.0)
    estimated_dp_frac: float = Field(..., gt=0.0, lt=0.5)
    energy_balance_rel_err: float = Field(..., ge=0.0)
    exit_mole_fractions: dict[str, float] = Field(default_factory=dict)
