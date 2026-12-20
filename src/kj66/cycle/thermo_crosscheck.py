"""Independent real-gas thermodynamic cross-check using CoolProp and Cantera."""

from __future__ import annotations

import cantera as ct
from CoolProp.CoolProp import PropsSI

from kj66.schemas import CycleResult, EngineSpec, StationID, StrictModel


class ThermoCrossCheckReport(StrictModel):
    """Comparison between pyCycle CEA and independent CoolProp/Cantera real-gas states."""

    st2_cp_pycycle: float
    st2_cp_coolprop: float
    st2_cp_rel_err: float
    st3_cp_pycycle: float
    st3_cp_coolprop: float
    st3_cp_rel_err: float
    comp_dh_pycycle_j_kg: float
    comp_dh_coolprop_j_kg: float
    comp_dh_rel_err: float
    st4_cp_pycycle: float
    st4_cp_cantera: float
    st4_cp_rel_err: float
    st5_cp_pycycle: float
    st5_cp_cantera: float
    st5_cp_rel_err: float
    turb_dh_pycycle_j_kg: float
    turb_dh_cantera_j_kg: float
    turb_dh_rel_err: float
    max_cp_rel_err: float
    max_dh_rel_err: float


def crosscheck_cycle_thermo(spec: EngineSpec, cycle: CycleResult) -> ThermoCrossCheckReport:
    """Verify pyCycle CEA thermodynamics against CoolProp (cold section) and Cantera (hot section)."""
    st2 = cycle.stations[int(StationID.COMP_INLET)]
    st3 = cycle.stations[int(StationID.COMP_EXIT)]
    st4 = cycle.stations[int(StationID.TURB_INLET)]
    st5 = cycle.stations[int(StationID.TURB_EXIT)]

    # Cold section: real-gas dry air via CoolProp HEOS
    cp2_cp = float(PropsSI("Cpmass", "T", st2.ts_k, "P", st2.ps_pa, "Air"))
    cp3_cp = float(PropsSI("Cpmass", "T", st3.ts_k, "P", st3.ps_pa, "Air"))
    h2t_cp = float(PropsSI("Hmass", "T", st2.tt_k, "P", st2.pt_pa, "Air"))
    h3t_cp = float(PropsSI("Hmass", "T", st3.tt_k, "P", st3.pt_pa, "Air"))
    dh_comp_coolprop = h3t_cp - h2t_cp
    dh_comp_pycycle = cycle.w_comp_w / st2.mdot_kg_s

    # Hot section: equilibrium combustion products via Cantera n-dodecane surrogate
    gas = ct.Solution(spec.fuel.cantera_mechanism)
    # Build reactant mixture at the cycle FAR (mass basis: 1 kg air + far kg fuel)
    far = max(st4.far, 1e-6)
    # Standard dry air mass fractions (O2: 0.2314, N2: 0.7686)
    y_air_o2 = 0.2314
    y_air_n2 = 0.7686
    total_m = 1.0 + far
    y_react = {
        spec.fuel.cantera_fuel_species: far / total_m,
        "o2": y_air_o2 / total_m,
        "n2": y_air_n2 / total_m,
    }
    # Normalize species case against mechanism names
    sp_map = {s.lower(): s for s in gas.species_names}
    y_mapped = {sp_map[k.lower()]: v for k, v in y_react.items()}

    # Station 4 equilibrium at (Tt4, Pt4) -> total enthalpy & cp at (Ts4, Ps4)
    gas.TPY = st4.tt_k, st4.pt_pa, y_mapped
    gas.equilibrate("TP")
    h4t_ct = float(gas.enthalpy_mass)
    gas.TP = st4.ts_k, st4.ps_pa
    gas.equilibrate("TP")
    cp4_ct = float(gas.cp_mass)

    # Station 5 equilibrium at (Tt5, Pt5) -> total enthalpy & cp at (Ts5, Ps5)
    gas.TP = st5.tt_k, st5.pt_pa
    gas.equilibrate("TP")
    h5t_ct = float(gas.enthalpy_mass)
    gas.TP = st5.ts_k, st5.ps_pa
    gas.equilibrate("TP")
    cp5_ct = float(gas.cp_mass)

    dh_turb_cantera = h4t_ct - h5t_ct
    dh_turb_pycycle = cycle.w_turb_w / st4.mdot_kg_s

    st2_cp_err = abs(st2.cp_j_per_kg_k - cp2_cp) / cp2_cp
    st3_cp_err = abs(st3.cp_j_per_kg_k - cp3_cp) / cp3_cp
    st4_cp_err = abs(st4.cp_j_per_kg_k - cp4_ct) / cp4_ct
    st5_cp_err = abs(st5.cp_j_per_kg_k - cp5_ct) / cp5_ct
    comp_dh_err = abs(dh_comp_pycycle - dh_comp_coolprop) / abs(dh_comp_coolprop)
    turb_dh_err = abs(dh_turb_pycycle - dh_turb_cantera) / abs(dh_turb_cantera)

    return ThermoCrossCheckReport(
        st2_cp_pycycle=st2.cp_j_per_kg_k,
        st2_cp_coolprop=cp2_cp,
        st2_cp_rel_err=st2_cp_err,
        st3_cp_pycycle=st3.cp_j_per_kg_k,
        st3_cp_coolprop=cp3_cp,
        st3_cp_rel_err=st3_cp_err,
        comp_dh_pycycle_j_kg=dh_comp_pycycle,
        comp_dh_coolprop_j_kg=dh_comp_coolprop,
        comp_dh_rel_err=comp_dh_err,
        st4_cp_pycycle=st4.cp_j_per_kg_k,
        st4_cp_cantera=cp4_ct,
        st4_cp_rel_err=st4_cp_err,
        st5_cp_pycycle=st5.cp_j_per_kg_k,
        st5_cp_cantera=cp5_ct,
        st5_cp_rel_err=st5_cp_err,
        turb_dh_pycycle_j_kg=dh_turb_pycycle,
        turb_dh_cantera_j_kg=dh_turb_cantera,
        turb_dh_rel_err=turb_dh_err,
        max_cp_rel_err=max(st2_cp_err, st3_cp_err, st4_cp_err, st5_cp_err),
        max_dh_rel_err=max(comp_dh_err, turb_dh_err),
    )
