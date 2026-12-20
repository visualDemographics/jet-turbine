"""Canonical EngineSpec schema (strict SI units) for KJ-66 micro-turbojets."""

from __future__ import annotations

from pydantic import Field, model_validator

from .common import StrictModel


class AmbientSpec(StrictModel):
    """Ambient flight / sea-level static conditions (SI)."""

    p0_pa: float = Field(101325.0, gt=0.0, description="Ambient static pressure [Pa]")
    t0_k: float = Field(288.15, gt=150.0, lt=400.0, description="Ambient static temperature [K]")
    mach0: float = Field(0.0, ge=0.0, lt=2.0, description="Flight Mach number [-]")
    altitude_m: float = Field(0.0, ge=0.0, description="Geometric altitude [m]")


class FuelSpec(StrictModel):
    """Fuel thermodynamic and chemical kinetics properties (SI)."""

    name: str = Field("Jet-A", description="Human-readable fuel identifier")
    pycycle_fuel_type: str = Field("Jet-A(g)", description="pyCycle JANAF/CEA reactant name")
    cantera_mechanism: str = Field("nDodecane_Reitz.yaml", description="Cantera mechanism YAML")
    cantera_fuel_species: str = Field("c12h26", description="Fuel species in Cantera mechanism")
    lhv_j_per_kg: float = Field(43.1e6, gt=1.0e6, description="Lower heating value [J/kg]")
    density_kg_per_m3: float = Field(800.0, gt=100.0, description="Liquid fuel density [kg/m^3]")
    fuel_temp_k: float = Field(298.15, gt=200.0, lt=700.0, description="Fuel supply temperature [K]")


class ComponentAssumptions(StrictModel):
    """Design-point micro-scale component efficiencies and loss budgets."""

    eta_inlet_recovery: float = Field(0.99, gt=0.8, le=1.0, description="Intake total pressure recovery Pt2/Pt0 [-]")
    eta_comp_is: float = Field(0.75, gt=0.4, lt=1.0, description="Compressor isentropic efficiency [-]")
    eta_turb_is: float = Field(0.80, gt=0.4, lt=1.0, description="Turbine isentropic efficiency [-]")
    eta_comb: float = Field(0.95, gt=0.5, le=1.0, description="Combustion heat-release efficiency [-]")
    dp_comb_frac: float = Field(0.05, ge=0.0, lt=0.25, description="Combustor total pressure drop dPt/Pt3 [-]")
    eta_mech: float = Field(0.98, gt=0.8, le=1.0, description="Shaft mechanical efficiency [-]")
    nozzle_cv: float = Field(0.97, gt=0.8, le=1.0, description="Convergent nozzle velocity coefficient [-]")
    bleed_frac: float = Field(
        0.015, ge=0.0, lt=0.1, description="Bearing cooling/lubrication bleed fraction of mdot2 [-]"
    )


class GeometryAnchors(StrictModel):
    """KJ-66 primary physical hardware anchors from Schreckling/Artes blueprints (SI [m])."""

    casing_od_m: float = Field(0.111, gt=0.0)
    shroud_id_m: float = Field(0.1074, gt=0.0)
    overall_length_m: float = Field(0.240, gt=0.0)

    # Centrifugal compressor (KKK K26-2670GA)
    impeller_tip_d_m: float = Field(0.066, gt=0.0)
    impeller_inlet_hub_d_m: float = Field(0.0135, gt=0.0)
    impeller_inlet_shroud_d_m: float = Field(0.0462, gt=0.0)
    impeller_axial_length_m: float = Field(0.031, gt=0.0)
    impeller_blade_axial_length_m: float = Field(0.0225, gt=0.0)
    impeller_bore_d_m: float = Field(0.007, gt=0.0)
    impeller_tip_clearance_m: float = Field(0.0002, gt=0.0)
    impeller_backsweep_deg: float = Field(25.0, ge=0.0, le=55.0)
    impeller_main_blades: int = Field(6, ge=4, le=30)
    impeller_splitter_blades: int = Field(6, ge=0, le=30)

    # Diffuser (15 wedges + 36 axial deswirl vanes)
    diffuser_vanes: int = Field(15, ge=6, le=40)
    diffuser_inlet_d_m: float = Field(0.0665, gt=0.0)
    diffuser_wedge_le_d_m: float = Field(0.072, gt=0.0)
    diffuser_wedge_te_d_m: float = Field(0.091, gt=0.0)
    diffuser_channel_width_m: float = Field(0.0065, gt=0.0)
    diffuser_deswirl_vanes: int = Field(36, ge=0, le=72)

    # Annular vaporizing combustor (Blatts E, F, G)
    combustor_inner_liner_id_m: float = Field(0.043, gt=0.0)
    combustor_outer_liner_id_m: float = Field(0.094, gt=0.0)
    combustor_inner_length_m: float = Field(0.076, gt=0.0)
    combustor_outer_length_m: float = Field(0.070, gt=0.0)
    combustor_liner_thickness_m: float = Field(0.0004, gt=0.0)
    combustor_vaporizer_tubes: int = Field(6, ge=4, le=24)
    combustor_vaporizer_od_m: float = Field(0.006, gt=0.0)
    combustor_vaporizer_length_m: float = Field(0.062, gt=0.0)

    # Axial turbine (15-vane Inconel 600 NGV + 23-blade Inconel 713C cast wheel)
    ngv_vanes: int = Field(15, ge=8, le=40)
    ngv_exit_angle_deg: float = Field(60.0, ge=45.0, le=78.0)
    ngv_shroud_id_m: float = Field(0.0664, gt=0.0)
    turbine_blades: int = Field(23, ge=10, le=60)
    turbine_tip_d_m: float = Field(0.066, gt=0.0)
    turbine_hub_d_m: float = Field(0.0445, gt=0.0)
    turbine_tip_clearance_m: float = Field(0.00015, gt=0.0)
    turbine_blade_chord_m: float = Field(0.0065, gt=0.0)
    turbine_disk_thickness_m: float = Field(0.0076, gt=0.0)
    turbine_bore_d_m: float = Field(0.008, gt=0.0)

    # Exhaust nozzle & cone (Blatts H, N)
    nozzle_inlet_d_m: float = Field(0.0664, gt=0.0)
    nozzle_exit_d_m: float = Field(0.0533, gt=0.0)
    nozzle_length_m: float = Field(0.024, gt=0.0)
    exhaust_cone_base_d_m: float = Field(0.044, gt=0.0)
    exhaust_cone_length_m: float = Field(0.075, gt=0.0)
    exhaust_cone_tip_d_m: float = Field(0.010, gt=0.0)

    # Shaft & bearings (Blatts B, C: tool steel shaft + 2x ISO 608 C3)
    shaft_total_length_m: float = Field(0.165, gt=0.0)
    shaft_bearing_span_m: float = Field(0.087, gt=0.0)
    shaft_center_od_m: float = Field(0.0145, gt=0.0)
    shaft_bearing_journal_d_m: float = Field(0.008, gt=0.0)
    shaft_front_overhang_m: float = Field(0.048, gt=0.0)
    shaft_rear_overhang_m: float = Field(0.030, gt=0.0)
    shaft_tunnel_length_m: float = Field(0.100, gt=0.0)
    shaft_tunnel_od_m: float = Field(0.026, gt=0.0)
    bearing_od_m: float = Field(0.022, gt=0.0)
    bearing_width_m: float = Field(0.007, gt=0.0)
    bearing_preload_n: float = Field(40.0, gt=0.0)

    @model_validator(mode="after")
    def _check_radial_order(self) -> "GeometryAnchors":
        if not (self.impeller_bore_d_m < self.impeller_inlet_hub_d_m < self.impeller_inlet_shroud_d_m < self.impeller_tip_d_m):
            raise ValueError("Impeller diameters must satisfy bore < inlet_hub < inlet_shroud < tip")
        if not (self.turbine_bore_d_m < self.turbine_hub_d_m < self.turbine_tip_d_m <= self.ngv_shroud_id_m):
            raise ValueError("Turbine diameters must satisfy bore < hub < tip <= ngv_shroud_id")
        if not (self.combustor_inner_liner_id_m < self.combustor_outer_liner_id_m < self.shroud_id_m < self.casing_od_m):
            raise ValueError("Radial casing/liner envelope must satisfy inner_liner < outer_liner < shroud_id < casing_od")
        return self


class MaterialLimits(StrictModel):
    """Material physical properties and aero-mechanical limits (SI)."""

    impeller_material: str = Field("Al-2618 / Cast Al")
    impeller_density_kg_m3: float = Field(2760.0, gt=0.0)
    max_impeller_tip_speed_m_s: float = Field(480.0, gt=0.0)

    turbine_material: str = Field("Inconel 713C")
    turbine_density_kg_m3: float = Field(7910.0, gt=0.0)
    turbine_allowable_root_stress_pa: float = Field(450.0e6, gt=0.0, description="Allowable creep/centrifugal root stress at ~650-700 C metal temp [Pa]")
    max_turbine_an2_m2_rpm2: float = Field(3.5e7, gt=0.0, description="Empirical uncooled cast micro-turbine AN^2 bound [m^2*RPM^2]")
    max_tt4_k: float = Field(1150.0, gt=600.0)
    max_egt_k: float = Field(923.15, gt=500.0)

    shaft_material: str = Field("Tool Steel 4340/1.2210")
    shaft_density_kg_m3: float = Field(7850.0, gt=0.0)
    shaft_youngs_modulus_pa: float = Field(205.0e9, gt=0.0)
    shaft_poisson_ratio: float = Field(0.29, gt=0.0, lt=0.5)
    min_critical_speed_margin_pct: float = Field(15.0, ge=5.0, le=50.0)


class ValidationTargets(StrictModel):
    """Published KJ-66 75 N reference metrics (validation bounds ONLY, never hardcoded outputs)."""

    target_thrust_n: float = Field(75.0, gt=0.0)
    target_egt_k: float = Field(843.15, gt=0.0)
    target_fuel_flow_ml_min: float = Field(260.0, gt=0.0)
    target_opr: float = Field(2.2, gt=1.0)
    target_mass_flow_kg_s: float = Field(0.22, gt=0.0)


class EngineSpec(StrictModel):
    """Top-level canonical specification for the KJ-66 micro-turbojet."""

    engine_name: str = Field("KJ-66-75N")
    design_rpm: float = Field(117000.0, gt=10000.0, lt=300000.0)
    off_design_rpm_min: float = Field(80000.0, gt=10000.0)
    off_design_rpm_max: float = Field(120000.0, gt=10000.0)
    mass_flow_air_kg_s: float = Field(0.22, gt=0.01, lt=5.0)
    opr: float = Field(2.2, gt=1.1, lt=10.0)
    design_tt4_k: float = Field(985.0, gt=600.0, lt=1600.0, description="Initial/design turbine inlet total temperature [K]")

    ambient: AmbientSpec = Field(default_factory=AmbientSpec)
    fuel: FuelSpec = Field(default_factory=FuelSpec)
    components: ComponentAssumptions = Field(default_factory=ComponentAssumptions)
    geometry: GeometryAnchors = Field(default_factory=GeometryAnchors)
    materials: MaterialLimits = Field(default_factory=MaterialLimits)
    validation_targets: ValidationTargets = Field(default_factory=ValidationTargets)

    @property
    def design_omega_rad_s(self) -> float:
        import math

        return self.design_rpm * 2.0 * math.pi / 60.0
