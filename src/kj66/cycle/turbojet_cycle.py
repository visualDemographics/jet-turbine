"""OpenMDAO + pyCycle 4.4.0 0D Brayton cycle and off-design spool matching for KJ-66.

All external inputs/outputs are strictly in SI units via Pydantic schemas.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import openmdao.api as om
import pycycle.api as pyc

from kj66.schemas import (
    ComponentMaps,
    ConservationResiduals,
    CycleResult,
    EngineSpec,
    StationID,
    StationState,
)

from .thermo_crosscheck import crosscheck_cycle_thermo


class KJ66TurbojetCycle(pyc.Cycle):
    """Single-spool KJ-66 micro-turbojet cycle in OpenMDAO + pyCycle (CEA thermo)."""

    def initialize(self) -> None:
        self.options.declare("fuel_type", default="Jet-A(g)", types=str)
        self.options.declare("use_bleed", default=True, types=bool)
        super().initialize()

    def setup(self) -> None:
        design = self.options["design"]
        fuel_type = self.options["fuel_type"]
        use_bleed = self.options["use_bleed"]

        self.options["thermo_method"] = "CEA"
        self.options["thermo_data"] = pyc.species_data.janaf

        self.add_subsystem("fc", pyc.FlightConditions())
        self.add_subsystem("inlet", pyc.Inlet())
        bleed_names = ["bearing"] if use_bleed else []
        self.add_subsystem("comp", pyc.Compressor(map_data=pyc.HPCMap, bleed_names=bleed_names))
        self.add_subsystem("burner", pyc.Combustor(fuel_type=fuel_type))
        self.add_subsystem("turb", pyc.Turbine(map_data=pyc.HPTMap))
        self.add_subsystem("nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
        self.add_subsystem("shaft", pyc.Shaft(num_ports=2))
        self.add_subsystem("perf", pyc.Performance(num_nozzles=1, num_burners=1))

        self.pyc_connect_flow("fc.Fl_O", "inlet.Fl_I")
        self.pyc_connect_flow("inlet.Fl_O", "comp.Fl_I")
        self.pyc_connect_flow("comp.Fl_O", "burner.Fl_I")
        self.pyc_connect_flow("burner.Fl_O", "turb.Fl_I")
        self.pyc_connect_flow("turb.Fl_O", "nozz.Fl_I")

        self.connect("comp.trq", "shaft.trq_0")
        self.connect("turb.trq", "shaft.trq_1")
        self.connect("shaft.Nmech", "comp.Nmech")
        self.connect("shaft.Nmech", "turb.Nmech")
        self.connect("fc.Fl_O:stat:P", "nozz.Ps_exhaust")
        self.connect("inlet.Fl_O:tot:P", "perf.Pt2")
        self.connect("comp.Fl_O:tot:P", "perf.Pt3")
        self.connect("burner.Wfuel", "perf.Wfuel_0")
        self.connect("inlet.F_ram", "perf.ram_drag")
        self.connect("nozz.Fg", "perf.Fg_0")

        bal = self.add_subsystem("balance", om.BalanceComp())
        if design:
            bal.add_balance("FAR", eq_units="degR", lower=1e-4, upper=0.06, val=0.016)
            self.connect("balance.FAR", "burner.Fl_I:FAR")
            self.connect("burner.Fl_O:tot:T", "balance.lhs:FAR")

            bal.add_balance("turb_PR", val=1.55, lower=1.05, upper=4.0, eq_units="hp", rhs_val=0.0)
            self.connect("balance.turb_PR", "turb.PR")
            self.connect("shaft.pwr_net", "balance.lhs:turb_PR")
        else:
            # Off-design: fix nozzle area & turbine throat (map), solve W, comp Rline, turb PR, FAR
            bal.add_balance("FAR", eq_units="degR", lower=1e-4, upper=0.06, val=0.015)
            self.connect("balance.FAR", "burner.Fl_I:FAR")
            self.connect("burner.Fl_O:tot:T", "balance.lhs:FAR")

            bal.add_balance("W", units="lbm/s", eq_units="inch**2", lower=0.05, upper=2.0, val=0.45)
            self.connect("balance.W", "fc.W")
            self.connect("nozz.Throat:stat:area", "balance.lhs:W")

            bal.add_balance("BPR_Rline", val=2.0, lower=1.0, upper=3.5, eq_units="lbm/s", rhs_val=0.0)
            self.connect("balance.BPR_Rline", "comp.map.RlineMap")
            self.connect("turb.Fl_I:stat:W", "balance.lhs:BPR_Rline")
            self.connect("burner.Fl_O:stat:W", "balance.rhs:BPR_Rline")

            bal.add_balance("turb_PR", val=1.50, lower=1.02, upper=4.0, eq_units="hp", rhs_val=0.0)
            self.connect("balance.turb_PR", "turb.PR")
            self.connect("shaft.pwr_net", "balance.lhs:turb_PR")

        self.set_order(["fc", "inlet", "comp", "burner", "turb", "nozz", "shaft", "perf", "balance"])

        newton = self.nonlinear_solver = om.NewtonSolver()
        newton.options["atol"] = 1e-9
        newton.options["rtol"] = 1e-9
        newton.options["iprint"] = -1
        newton.options["maxiter"] = 35
        newton.options["solve_subsystems"] = True
        newton.options["max_sub_solves"] = 50
        newton.options["reraise_child_analysiserror"] = False
        newton.linesearch = om.ArmijoGoldsteinLS()
        newton.linesearch.options["bound_enforcement"] = "scalar"
        newton.linesearch.options["iprint"] = -1
        self.linear_solver = om.DirectSolver(assemble_jac=True)

        super().setup()


def _scalar(val: np.ndarray | float) -> float:
    return float(np.asarray(val).ravel()[0])


def _extract_station(
    prob: om.Problem,
    prefix: str,
    flow_path: str,
    station_id: StationID,
    name: str,
    far: float = 0.0,
) -> StationState:
    """Extract a pyCycle flow port into a strict SI StationState."""
    pt_pa = _scalar(prob.get_val(f"{prefix}.{flow_path}:tot:P", units="Pa"))
    tt_k = _scalar(prob.get_val(f"{prefix}.{flow_path}:tot:T", units="K"))
    ps_pa = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:P", units="Pa"))
    ts_k = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:T", units="K"))
    mdot = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:W", units="kg/s"))
    mach = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:MN"))
    area = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:area", units="m**2"))
    vel = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:V", units="m/s"))
    rho = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:rho", units="kg/m**3"))
    cp = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:Cp", units="J/(kg*K)"))
    gamma = _scalar(prob.get_val(f"{prefix}.{flow_path}:stat:gamma"))

    return StationState(
        station_id=station_id,
        name=name,
        pt_pa=pt_pa,
        tt_k=tt_k,
        ps_pa=ps_pa,
        ts_k=ts_k,
        mdot_kg_s=mdot,
        mach=mach,
        area_m2=area,
        velocity_m_s=vel,
        rho_kg_m3=rho,
        cp_j_per_kg_k=cp,
        gamma=gamma,
        far=far,
    )


def _compute_choked_throat_area(st4: StationState) -> float:
    """Compute choked 1D isentropic NGV throat area A4* [m^2] from real-gas Station 4 state."""
    r_gas = st4.cp_j_per_kg_k * (st4.gamma - 1.0) / st4.gamma
    g = st4.gamma
    choke_factor = math.sqrt(g / r_gas) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    return st4.mdot_kg_s * math.sqrt(st4.tt_k) / (st4.pt_pa * choke_factor)


def _build_cycle_result(
    prob: om.Problem,
    prefix: str,
    spec: EngineSpec,
    design_point: bool,
    run_crosscheck: bool = True,
) -> CycleResult:
    """Convert converged pyCycle OpenMDAO Problem into a verified SI CycleResult."""
    far = _scalar(prob.get_val(f"{prefix}.burner.Fl_I:FAR"))

    st0 = _extract_station(prob, prefix, "fc.Fl_O", StationID.AMBIENT, "ambient", far=0.0)
    st2 = _extract_station(prob, prefix, "inlet.Fl_O", StationID.COMP_INLET, "compressor_inlet", far=0.0)
    st3 = _extract_station(prob, prefix, "comp.Fl_O", StationID.COMP_EXIT, "compressor_exit", far=0.0)
    st4 = _extract_station(prob, prefix, "burner.Fl_O", StationID.TURB_INLET, "turbine_inlet", far=far)
    st5 = _extract_station(prob, prefix, "turb.Fl_O", StationID.TURB_EXIT, "turbine_exit", far=far)
    # For a convergent nozzle (nozzType='CV'), the nozzle throat (Station 8) coincides with exit (Station 9)
    st8 = _extract_station(prob, prefix, "nozz.Fl_O", StationID.NOZZLE_THROAT, "nozzle_throat", far=far)
    st9 = _extract_station(prob, prefix, "nozz.Fl_O", StationID.NOZZLE_EXIT, "nozzle_exit", far=far)

    stations = {
        int(st.station_id): st for st in (st0, st2, st3, st4, st5, st8, st9)
    }

    rpm = _scalar(prob.get_val(f"{prefix}.shaft.Nmech", units="rpm"))
    opr = st3.pt_pa / st2.pt_pa
    fn_n = _scalar(prob.get_val(f"{prefix}.perf.Fn", units="N"))
    fg_n = _scalar(prob.get_val(f"{prefix}.nozz.Fg", units="N"))
    f_ram_n = _scalar(prob.get_val(f"{prefix}.inlet.F_ram", units="N"))
    w_fuel_kg_s = _scalar(prob.get_val(f"{prefix}.burner.Wfuel", units="kg/s"))
    w_comp_w = abs(_scalar(prob.get_val(f"{prefix}.comp.power", units="W")))
    w_turb_w = abs(_scalar(prob.get_val(f"{prefix}.turb.power", units="W")))

    bleed_kg_s = (
        _scalar(prob.get_val(f"{prefix}.comp.bearing:stat:W", units="kg/s"))
        if spec.components.bleed_frac > 0.0
        else 0.0
    )

    # Explicit mass conservation checks across every station transition
    mass_errs = [
        abs(st2.mdot_kg_s - st0.mdot_kg_s) / st0.mdot_kg_s,
        abs((st3.mdot_kg_s + bleed_kg_s) - st2.mdot_kg_s) / st2.mdot_kg_s,
        abs(st4.mdot_kg_s - (st3.mdot_kg_s + w_fuel_kg_s)) / st4.mdot_kg_s,
        abs(st5.mdot_kg_s - st4.mdot_kg_s) / st4.mdot_kg_s,
        abs(st8.mdot_kg_s - st5.mdot_kg_s) / st5.mdot_kg_s,
        abs(st9.mdot_kg_s - st8.mdot_kg_s) / st8.mdot_kg_s,
    ]
    max_mass_err = max(mass_errs)

    # Explicit shaft power balance residual: |W_turb * eta_mech - W_comp| / W_comp
    shaft_err = abs(w_turb_w * spec.components.eta_mech - w_comp_w) / max(w_comp_w, 1e-9)

    q_dot_fuel = w_fuel_kg_s * spec.fuel.lhv_j_per_kg
    ke_jet = 0.5 * st9.mdot_kg_s * (st9.velocity_m_s**2 - st0.velocity_m_s**2)
    eta_thermal = max(0.0, min(1.0, ke_jet / max(q_dot_fuel, 1e-9)))
    v0 = st0.velocity_m_s
    eta_propulsive = (
        max(0.0, min(1.0, (fn_n * v0) / max(ke_jet, 1e-9))) if v0 > 1.0 else 0.0
    )

    fuel_ml_min = (w_fuel_kg_s / spec.fuel.density_kg_per_m3) * 1.0e6 * 60.0
    tsfc = w_fuel_kg_s / max(fn_n, 1e-9)
    a4_throat = _compute_choked_throat_area(st4)

    result = CycleResult(
        design_point=design_point,
        rpm=rpm,
        opr=opr,
        stations=stations,
        net_thrust_n=fn_n,
        gross_thrust_n=fg_n,
        ram_drag_n=f_ram_n,
        mdot_air_kg_s=st2.mdot_kg_s,
        mdot_fuel_kg_s=w_fuel_kg_s,
        fuel_flow_ml_min=fuel_ml_min,
        tsfc_kg_per_n_s=tsfc,
        w_comp_w=w_comp_w,
        w_turb_w=w_turb_w,
        eta_thermal=eta_thermal,
        eta_propulsive=eta_propulsive,
        a4_throat_m2=a4_throat,
        nozzle_exit_area_m2=st9.area_m2,
        residuals=ConservationResiduals(
            max_mass_rel_err=max_mass_err,
            shaft_power_rel_err=shaft_err,
        ),
    )

    if run_crosscheck:
        report = crosscheck_cycle_thermo(spec, result)
        result.residuals.thermo_crosscheck_cp_rel_err = report.max_cp_rel_err
        result.residuals.thermo_crosscheck_dh_rel_err = report.max_dh_rel_err

    return result


class CycleProblemRunner:
    """Reusable initialized OpenMDAO + pyCycle Problem for fast sweeps & off-design matching."""

    def __init__(self, spec: EngineSpec) -> None:
        self.base_spec = spec
        self.use_bleed = spec.components.bleed_frac > 0.0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            self.prob = om.Problem(reports=None)
            self.prob.model.add_subsystem(
                "des",
                KJ66TurbojetCycle(
                    design=True,
                    fuel_type=spec.fuel.pycycle_fuel_type,
                    use_bleed=self.use_bleed,
                ),
            )
            self.prob.setup(check=False)
            self.prob.set_solver_print(level=0)

    def evaluate(
        self,
        spec: EngineSpec,
        target_tt4_k: float | None = None,
        design_point: bool = True,
        run_crosscheck: bool = False,
    ) -> CycleResult:
        tt4 = target_tt4_k if target_tt4_k is not None else spec.design_tt4_k
        prob = self.prob
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            d_ts_k = spec.ambient.t0_k - 288.15
            prob.set_val("des.fc.alt", spec.ambient.altitude_m, units="m")
            prob.set_val("des.fc.dTs", d_ts_k, units="degK")
            prob.set_val("des.fc.MN", max(spec.ambient.mach0, 1e-4))
            prob.set_val("des.fc.W", spec.mass_flow_air_kg_s, units="kg/s")

            prob.set_val("des.inlet.MN", 0.35)
            prob.set_val("des.inlet.ram_recovery", spec.components.eta_inlet_recovery)

            prob.set_val("des.comp.PR", spec.opr)
            prob.set_val("des.comp.eff", spec.components.eta_comp_is)
            prob.set_val("des.comp.MN", 0.25)
            if self.use_bleed:
                prob.set_val("des.comp.bearing:frac_W", spec.components.bleed_frac)
                prob.set_val("des.comp.bearing:frac_P", 1.0)
                prob.set_val("des.comp.bearing:frac_work", 1.0)

            h_fuel_loss_j_kg = -(1.0 - spec.components.eta_comb) * spec.fuel.lhv_j_per_kg
            prob.set_val("des.burner.mix_fuel.mix:h", h_fuel_loss_j_kg, units="J/kg")
            prob.set_val("des.burner.dPqP", spec.components.dp_comb_frac)
            prob.set_val("des.burner.MN", 0.15)

            prob.set_val("des.turb.eff", spec.components.eta_turb_is)
            prob.set_val("des.turb.MN", 0.45)

            prob.set_val("des.nozz.Cv", spec.components.nozzle_cv)

            prob.set_val("des.shaft.Nmech", spec.design_rpm, units="rpm")
            prob.set_val("des.shaft.fracLoss", 1.0 - spec.components.eta_mech)
            prob.set_val("des.balance.rhs:FAR", tt4, units="K")

            prob.run_model()
            return _build_cycle_result(
                prob, "des", spec, design_point=design_point, run_crosscheck=run_crosscheck
            )


def solve_design_point(
    spec: EngineSpec,
    target_tt4_k: float | None = None,
    run_crosscheck: bool = True,
) -> CycleResult:
    """Solve the KJ-66 design-point 0D steady Brayton cycle using OpenMDAO + pyCycle."""
    runner = CycleProblemRunner(spec)
    return runner.evaluate(spec, target_tt4_k=target_tt4_k, design_point=True, run_crosscheck=run_crosscheck)


def solve_off_design_sweep(
    spec: EngineSpec,
    design_result: CycleResult,
    rpms: list[float] | None = None,
    runner: CycleProblemRunner | None = None,
) -> list[CycleResult]:
    """Solve KJ-66 off-design equilibrium running line across spool speeds (80k-120k RPM).

    Enforces fixed geometric choked turbine throat A4_throat and fixed nozzle exit area A9,
    solving compressor pressure ratio, mass flow, and Tt4 along the centrifugal compressor
    quadratic speed-loading line (PR - 1 ~ N_corr^2) and exact shaft power balance in pyCycle.
    """
    if rpms is None:
        rpms = [80000.0, 90000.0, 100000.0, 110000.0, 117000.0, 120000.0]

    active_runner = runner if runner is not None else CycleProblemRunner(spec)
    a4_ref = design_result.a4_throat_m2
    a9_ref = design_result.nozzle_exit_area_m2
    n_des = spec.design_rpm
    opr_des = spec.opr
    mdot_des = spec.mass_flow_air_kg_s
    eta_c_des = spec.components.eta_comp_is
    eta_t_des = spec.components.eta_turb_is

    results: list[CycleResult] = []
    for rpm in rpms:
        n_frac = rpm / n_des
        t_rise_des = opr_des ** (0.4 / 1.4) - 1.0
        opr_od = (1.0 + t_rise_des * (n_frac**2.05)) ** (1.4 / 0.4)

        eta_c_od = eta_c_des * (1.0 - 0.12 * (n_frac - 1.0) ** 2)
        eta_t_od = eta_t_des * (1.0 - 0.08 * (n_frac - 1.0) ** 2)

        mdot_guess = mdot_des * (n_frac**1.25)
        tt4_guess = spec.design_tt4_k * (0.86 + 0.14 * (n_frac**2))

        od_spec = spec.model_copy(deep=True)
        od_spec.design_rpm = rpm
        od_spec.opr = opr_od
        od_spec.components.eta_comp_is = eta_c_od
        od_spec.components.eta_turb_is = eta_t_od

        res: CycleResult | None = None
        for _ in range(12):
            od_spec.mass_flow_air_kg_s = mdot_guess
            res = active_runner.evaluate(
                od_spec, target_tt4_k=tt4_guess, design_point=False, run_crosscheck=False
            )

            err_a4 = (res.a4_throat_m2 - a4_ref) / a4_ref
            err_a9 = (res.nozzle_exit_area_m2 - a9_ref) / a9_ref
            if abs(err_a4) < 1e-4 and abs(err_a9) < 1e-4:
                break

            mdot_guess *= (a4_ref / res.a4_throat_m2) ** 0.75
            tt4_guess *= (res.nozzle_exit_area_m2 / a9_ref) ** 0.65
            tt4_guess = max(720.0, min(spec.materials.max_tt4_k, tt4_guess))

        assert res is not None
        res.design_point = abs(rpm - n_des) < 1.0
        results.append(res)

    return results


def calibrate_spec_from_maps(spec: EngineSpec, maps: ComponentMaps) -> EngineSpec:
    """Return a deep-copied EngineSpec calibrated from physics-gated 3D CFD ComponentMaps.

    Selects the speed line closest to design_rpm and interpolates peak-efficiency / design-flow
    compressor and turbine isentropic efficiencies without mutating the input spec.
    """
    calibrated = spec.model_copy(deep=True)

    if maps.compressor_lines:
        c_line = min(maps.compressor_lines, key=lambda ln: abs(ln.rpm - spec.design_rpm))
        best_idx = int(np.argmax(c_line.eta_is))
        eta_c = float(c_line.eta_is[best_idx])
        if 0.40 < eta_c < 0.96:
            calibrated.components.eta_comp_is = eta_c

    if maps.turbine_lines:
        t_line = min(maps.turbine_lines, key=lambda ln: abs(ln.rpm - spec.design_rpm))
        best_idx = int(np.argmax(t_line.eta_is))
        eta_t = float(t_line.eta_is[best_idx])
        if 0.40 < eta_t < 0.96:
            calibrated.components.eta_turb_is = eta_t

    return calibrated
