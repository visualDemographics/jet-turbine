"""Parametric sensitivity sweeps and diagnostic plots for the KJ-66 0D cycle."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kj66.schemas import CycleResult, EngineSpec

from .turbojet_cycle import CycleProblemRunner, solve_off_design_sweep


def run_parametric_sweeps(
    spec: EngineSpec,
    design_result: CycleResult,
) -> dict[str, list[dict[str, float]]]:
    """Run OPR, Tt4, component-efficiency, and off-design RPM sweeps."""
    runner = CycleProblemRunner(spec)
    opr_sweep: list[dict[str, float]] = []
    for opr in [1.8, 2.0, 2.2, 2.4, 2.6, 2.8]:
        s = spec.model_copy(deep=True)
        s.opr = opr
        r = runner.evaluate(s, design_point=True, run_crosscheck=False)
        opr_sweep.append(
            {
                "opr": opr,
                "thrust_n": r.net_thrust_n,
                "egt_k": r.stations[5].tt_k,
                "tsfc_mg_n_s": r.tsfc_kg_per_n_s * 1e6,
                "fuel_ml_min": r.fuel_flow_ml_min,
            }
        )

    tt4_sweep: list[dict[str, float]] = []
    for tt4 in [900.0, 940.0, 970.0, 1000.0, 1050.0, 1100.0]:
        r = runner.evaluate(spec, target_tt4_k=tt4, design_point=True, run_crosscheck=False)
        tt4_sweep.append(
            {
                "tt4_k": tt4,
                "thrust_n": r.net_thrust_n,
                "egt_k": r.stations[5].tt_k,
                "tsfc_mg_n_s": r.tsfc_kg_per_n_s * 1e6,
                "fuel_ml_min": r.fuel_flow_ml_min,
            }
        )

    eff_sweep: list[dict[str, float]] = []
    for eta_c in [0.70, 0.725, 0.75, 0.775, 0.80]:
        s = spec.model_copy(deep=True)
        s.components.eta_comp_is = eta_c
        r = runner.evaluate(s, design_point=True, run_crosscheck=False)
        eff_sweep.append(
            {
                "eta_comp_is": eta_c,
                "thrust_n": r.net_thrust_n,
                "egt_k": r.stations[5].tt_k,
                "tsfc_mg_n_s": r.tsfc_kg_per_n_s * 1e6,
            }
        )

    od_results = solve_off_design_sweep(spec, design_result, runner=runner)
    rpm_sweep = [
        {
            "rpm": r.rpm,
            "opr": r.opr,
            "mdot_air_kg_s": r.mdot_air_kg_s,
            "tt4_k": r.stations[4].tt_k,
            "egt_k": r.stations[5].tt_k,
            "thrust_n": r.net_thrust_n,
            "fuel_ml_min": r.fuel_flow_ml_min,
            "tsfc_mg_n_s": r.tsfc_kg_per_n_s * 1e6,
        }
        for r in od_results
    ]

    return {
        "opr_sweep": opr_sweep,
        "tt4_sweep": tt4_sweep,
        "eff_sweep": eff_sweep,
        "rpm_sweep": rpm_sweep,
    }


def plot_cycle_sweeps(
    sweeps: dict[str, list[dict[str, float]]],
    out_dir: str | Path,
) -> Path:
    """Save 2x2 diagnostic plot of KJ-66 off-design & parametric cycle sweeps."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # 1. Off-design RPM vs Thrust (with KJ-66 bench anchors from Tabelle 2 / arXiv Table 5)
    rpm_d = sweeps["rpm_sweep"]
    axes[0, 0].plot([d["rpm"] / 1e3 for d in rpm_d], [d["thrust_n"] for d in rpm_d], "o-", label="0D pyCycle")
    axes[0, 0].scatter([82.0, 100.0, 117.0, 120.0], [30.0, 52.0, 75.0, 78.0], marker="x", color="red", label="KJ-66 Literature")
    axes[0, 0].set_xlabel("Spool Speed [kRPM]")
    axes[0, 0].set_ylabel("Net Thrust [N]")
    axes[0, 0].set_title("Off-Design Running Line: Thrust vs. RPM")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # 2. Off-design RPM vs OPR & EGT
    ax2 = axes[0, 1]
    ax2.plot([d["rpm"] / 1e3 for d in rpm_d], [d["opr"] for d in rpm_d], "s-", color="tab:blue", label="OPR")
    ax2.set_xlabel("Spool Speed [kRPM]")
    ax2.set_ylabel("OPR [-]", color="tab:blue")
    ax2.grid(True, alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot([d["rpm"] / 1e3 for d in rpm_d], [d["egt_k"] for d in rpm_d], "^--", color="tab:orange", label="EGT [K]")
    ax2_r.set_ylabel("EGT (Tt5) [K]", color="tab:orange")
    ax2.set_title("Off-Design Running Line: OPR & EGT")

    # 3. OPR Sensitivity
    opr_d = sweeps["opr_sweep"]
    axes[1, 0].plot([d["opr"] for d in opr_d], [d["thrust_n"] for d in opr_d], "o-", label="Thrust [N]")
    axes[1, 0].set_xlabel("Compressor Pressure Ratio (OPR)")
    axes[1, 0].set_ylabel("Static Thrust [N]")
    axes[1, 0].set_title("Design-Point OPR Sensitivity")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Tt4 Sensitivity
    tt4_d = sweeps["tt4_sweep"]
    axes[1, 1].plot([d["tt4_k"] for d in tt4_d], [d["thrust_n"] for d in tt4_d], "o-", color="tab:green", label="Thrust [N]")
    axes[1, 1].set_xlabel("Turbine Inlet Temperature Tt4 [K]")
    axes[1, 1].set_ylabel("Static Thrust [N]")
    axes[1, 1].set_title("Design-Point Tt4 Sensitivity")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = out / "cycle_sweeps.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path
