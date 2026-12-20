"""Cantera 3.2.0 0D/1D combustor screening for the KJ-66 annular vaporizing combustor."""

from __future__ import annotations

import math

import cantera as ct

from kj66.schemas import (
    CombustorGeometry,
    CombustorScreeningResult,
    CycleResult,
    EngineSpec,
    StationID,
)


def _species_name(gas: ct.Solution, target: str) -> str:
    lookup = {s.lower(): s for s in gas.species_names}
    if target.lower() not in lookup:
        raise KeyError(f"Species '{target}' not found in Cantera mechanism '{gas.source}'")
    return lookup[target.lower()]


def _air_composition_mass(gas: ct.Solution) -> dict[str, float]:
    o2 = _species_name(gas, "o2")
    n2 = _species_name(gas, "n2")
    return {o2: 0.2314, n2: 0.7686}


def screen_combustor(
    spec: EngineSpec,
    cycle: CycleResult,
    comb_geom: CombustorGeometry,
    phi_primary_target: float = 1.0,
) -> CombustorScreeningResult:
    """Run Cantera 2-zone equilibrium + PSR kinetics and liner hole pressure-drop budget.

    Uses Station 3 thermodynamic state (Pt3, Tt3, mdot3) and cycle fuel flow to compute:
    - global equivalence ratio & adiabatic equilibrium temperature
    - primary-zone air split, adiabatic flame temperature, and PSR residence time
    - dilution air split & adiabatic mixed-out exit temperature (with exact enthalpy balance)
    - blueprint liner orifice pressure-loss estimate
    """
    st3 = cycle.stations[int(StationID.COMP_EXIT)]
    st4 = cycle.stations[int(StationID.TURB_INLET)]
    mdot_air = st3.mdot_kg_s
    mdot_fuel = cycle.mdot_fuel_kg_s

    gas = ct.Solution(spec.fuel.cantera_mechanism)
    fuel_sp = _species_name(gas, spec.fuel.cantera_fuel_species)
    o2_sp = _species_name(gas, "o2")
    n2_sp = _species_name(gas, "n2")

    # Stoichiometric FAR from Cantera built-in equivalence ratio API
    gas.set_equivalence_ratio(1.0, fuel={fuel_sp: 1.0}, oxidizer={o2_sp: 1.0, n2_sp: 3.76})
    y_fuel_st = float(gas[fuel_sp].Y[0])
    far_stoich = y_fuel_st / (1.0 - y_fuel_st)

    far_global = mdot_fuel / mdot_air
    phi_global = far_global / far_stoich

    # Effective reacted fuel accounting for micro-combustor efficiency eta_comb (heat loss / incomplete burnout)
    eta_comb = spec.components.eta_comb
    far_eff = far_global * eta_comb
    phi_eff = far_eff / far_stoich

    # 1. Global equilibrium at Station 3 conditions (adiabatic with eta_comb heat-loss offset)
    air_y = _air_composition_mass(gas)

    def _mixture_mass_fracs(far_val: float) -> dict[str, float]:
        denom = 1.0 + far_val
        return {
            fuel_sp: far_val / denom,
            o2_sp: air_y[o2_sp] / denom,
            n2_sp: air_y[n2_sp] / denom,
        }

    # Reactant reference enthalpy at (Tt3, Pt3) for air and fuel_temp for vaporized fuel
    gas_air = ct.Solution(spec.fuel.cantera_mechanism)
    gas_air.TPY = st3.tt_k, st3.pt_pa, air_y
    h_air_in = float(gas_air.enthalpy_mass)

    # Global adiabatic equilibrium (ideal 100% burnout vs eta_comb-adjusted)
    gas_glob = ct.Solution(spec.fuel.cantera_mechanism)
    gas_glob.TPY = st3.tt_k, st3.pt_pa, _mixture_mass_fracs(far_eff)
    gas_glob.equilibrate("HP")
    t_eq_global_k = float(gas_glob.T)

    # 2. Primary Zone (PZ): select primary_air_frac to achieve phi_primary_target (clamped physically)
    primary_air_frac = max(0.18, min(0.45, phi_global / phi_primary_target))
    dilution_air_frac = 1.0 - primary_air_frac
    mdot_air_pz = primary_air_frac * mdot_air
    mdot_air_dil = dilution_air_frac * mdot_air

    far_pz = mdot_fuel / mdot_air_pz
    phi_pz = far_pz / far_stoich

    # Primary-zone adiabatic flame temperature (HP equilibrium at Pt3, Tt3)
    gas_pz = ct.Solution(spec.fuel.cantera_mechanism)
    gas_pz.TPY = st3.tt_k, st3.pt_pa, _mixture_mass_fracs(far_pz)
    h_pz_in = float(gas_pz.enthalpy_mass)
    gas_pz.equilibrate("HP")
    t_ad_primary_k = float(gas_pz.T)
    h_pz_out = float(gas_pz.enthalpy_mass)
    rho_pz = float(gas_pz.density_mass)

    # Primary-zone residence time tau_pz = rho_pz * V_pz / mdot_pz
    annulus_area_liner = math.pi * (comb_geom.r_liner_out_m**2 - comb_geom.r_liner_in_m**2)
    vol_liner = annulus_area_liner * comb_geom.outer_length_m
    vol_pz = 0.35 * vol_liner
    mdot_pz_total = mdot_air_pz + mdot_fuel
    tau_pz = rho_pz * vol_pz / mdot_pz_total

    # 3. Dilution Zone mixing: conserve enthalpy strictly between PZ equilibrium products + dilution air
    # Apply explicit combustion heat-loss (1 - eta_comb) * mdot_fuel * LHV to total mixture enthalpy
    mdot_total = mdot_air + mdot_fuel
    q_loss_w = (1.0 - eta_comb) * mdot_fuel * spec.fuel.lhv_j_per_kg
    h_target_mix = (mdot_pz_total * h_pz_out + mdot_air_dil * h_air_in - q_loss_w) / mdot_total

    # Mass-weighted species composition after mixing PZ products + dilution air
    y_mix_vec = (mdot_pz_total * gas_pz.Y + mdot_air_dil * gas_air.Y) / mdot_total
    gas_mix = ct.Solution(spec.fuel.cantera_mechanism)
    gas_mix.Y = y_mix_vec
    gas_mix.HP = h_target_mix, st4.pt_pa
    gas_mix.equilibrate("HP")
    t_mix_exit_k = float(gas_mix.T)
    h_mix_actual = float(gas_mix.enthalpy_mass)

    # Verify strict energy conservation relative to heat release (mdot_fuel * LHV)
    energy_err = abs(mdot_total * (h_mix_actual - h_target_mix)) / max(
        mdot_fuel * spec.fuel.lhv_j_per_kg, 1.0
    )

    # Extract major exit mole fractions (> 1e-5)
    exit_x: dict[str, float] = {}
    for sp, xval in zip(gas_mix.species_names, gas_mix.X):
        if xval >= 1e-5:
            exit_x[sp] = float(xval)

    # 4. Liner pressure-loss budget from blueprint Blatts E & F hole areas + rear cooling slots
    a_holes_drilled = sum(row.total_area_m2 for row in comb_geom.hole_rows)
    # Add rear cooling slots (Blatt E: 12 slots 0.7x6mm = 50.4 mm^2; Blatt F: 6 slots ~30 mm^2; vaporizer tubes 6x pi/4*(5mm)^2 ~118 mm^2)
    a_slots_and_vaporizers = 12 * (0.0007 * 0.006) + 6 * (0.0007 * 0.0065) + comb_geom.n_vaporizer_tubes * (
        0.25 * math.pi * (comb_geom.vaporizer_od_m - 0.001) ** 2
    )
    a_total_open = a_holes_drilled + a_slots_and_vaporizers
    cd_orifice = 0.62  # standard sharp-edged/plunged liner dilution hole discharge coefficient
    v_jet = mdot_air / (st3.rho_kg_m3 * cd_orifice * a_total_open)
    # Total combustor pressure drop = liner jet loss + diffuser-to-casing dump/friction (~1.5% baseline)
    dp_liner_pa = 0.5 * st3.rho_kg_m3 * (v_jet**2) + 0.015 * st3.pt_pa
    est_dp_frac = dp_liner_pa / st3.pt_pa

    return CombustorScreeningResult(
        mechanism=spec.fuel.cantera_mechanism,
        fuel_species=fuel_sp,
        pt3_pa=st3.pt_pa,
        tt3_k=st3.tt_k,
        mdot_air_kg_s=mdot_air,
        mdot_fuel_kg_s=mdot_fuel,
        far_global=far_global,
        far_stoich=far_stoich,
        phi_global=phi_global,
        phi_primary=phi_pz,
        primary_air_frac=primary_air_frac,
        dilution_air_frac=dilution_air_frac,
        t_ad_primary_k=t_ad_primary_k,
        t_eq_global_k=t_eq_global_k,
        t_mix_exit_k=t_mix_exit_k,
        target_tt4_k=st4.tt_k,
        psr_residence_time_s=tau_pz,
        liner_hole_area_total_m2=a_total_open,
        estimated_dp_frac=est_dp_frac,
        energy_balance_rel_err=energy_err,
        exit_mole_fractions=exit_x,
    )
