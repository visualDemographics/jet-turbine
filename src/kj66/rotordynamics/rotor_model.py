"""ROSS 3.2.0 Timoshenko shaft + disk + bearing rotordynamics model for the KJ-66 rotor."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ross as rs

from kj66.schemas import EngineSpec, MechanicalEnvelope, RotordynamicsResult


def build_kj66_rotor(
    spec: EngineSpec,
    mech: MechanicalEnvelope,
    bearing_stiffness_n_m: float = 1.5e7,
    bearing_damping_n_s_m: float = 250.0,
) -> tuple[rs.Rotor, dict[str, int]]:
    """Construct the stepped KJ-66 tool-steel shaft (Blatt B) with compressor/turbine disks & ISO 608 bearings."""
    g = spec.geometry
    m = spec.materials

    mat = rs.Material(
        name=m.shaft_material.replace(" ", "_").replace("/", "_"),
        rho=m.shaft_density_kg_m3,
        E=m.shaft_youngs_modulus_pa,
        Poisson=m.shaft_poisson_ratio,
    )

    # Discretize the 165 mm Blatt B stepped shaft into 16 Timoshenko elements with exact node indices:
    # Node 0: z = 0.000 m (front nut tip)
    # Node 3: z = 0.028 m (impeller CG)
    # Node 5: z = 0.0445 m (front ISO 608 C3 bearing center)
    # Nodes 6..12: central 87 mm stiff Ø14.5 mm shaft body (z = 0.048 .. 0.135 m)
    # Node 13: z = 0.1385 m (rear ISO 608 C3 bearing center, span = 94.0 mm c/c)
    # Node 15: z = 0.155 m (turbine wheel CG)
    # Node 16: z = 0.165 m (rear nut tip)
    d_imp_j = g.impeller_bore_d_m  # 7.0 mm
    d_brg_j = g.shaft_bearing_journal_d_m  # 8.0 mm
    d_mid = g.shaft_center_od_m  # 14.5 mm

    segments: list[tuple[float, float]] = [
        (0.010, d_imp_j),  # 0->1: M6 nose + front
        (0.009, d_imp_j),  # 1->2: impeller front half
        (0.009, d_imp_j),  # 2->3: impeller CG at node 3 (z=28mm)
        (0.011, d_imp_j),  # 3->4: impeller rear + spacer (z=39mm)
        (0.0055, d_brg_j),  # 4->5: front bearing center at node 5 (z=44.5mm)
        (0.0035, d_brg_j),  # 5->6: front bearing rear half -> shoulder (z=48mm)
        (0.0145, d_mid),  # 6->7: central shaft 1/6
        (0.0145, d_mid),  # 7->8: central shaft 2/6
        (0.0145, d_mid),  # 8->9: central shaft 3/6
        (0.0145, d_mid),  # 9->10: central shaft 4/6
        (0.0145, d_mid),  # 10->11: central shaft 5/6
        (0.0145, d_mid),  # 11->12: central shaft 6/6 -> rear shoulder (z=135mm)
        (0.0035, d_brg_j),  # 12->13: rear bearing center at node 13 (z=138.5mm)
        (0.0085, d_brg_j),  # 13->14: rear bearing + distance ring T (z=147mm)
        (0.0080, d_brg_j),  # 14->15: turbine wheel CG at node 15 (z=155mm)
        (0.0100, d_brg_j),  # 15->16: rear turbine nut (z=165mm)
    ]

    shaft_elements = [
        rs.ShaftElement(
            L=seg_l,
            idl=0.0,
            odl=seg_d,
            material=mat,
            shear_effects=True,
            rotary_inertia=True,
            gyroscopic=True,
        )
        for seg_l, seg_d in segments
    ]

    node_map = {
        "impeller": 3,
        "bearing_front": 5,
        "bearing_rear": 13,
        "turbine": 15,
    }

    disks = [
        rs.DiskElement(
            n=node_map["impeller"],
            m=mech.impeller_mass_kg,
            Id=mech.impeller_id_kg_m2,
            Ip=mech.impeller_ip_kg_m2,
            tag="compressor_impeller",
        ),
        rs.DiskElement(
            n=node_map["turbine"],
            m=mech.turbine_mass_kg,
            Id=mech.turbine_id_kg_m2,
            Ip=mech.turbine_ip_kg_m2,
            tag="turbine_wheel",
        ),
    ]

    bearings = [
        rs.BearingElement(
            n=node_map["bearing_front"],
            kxx=bearing_stiffness_n_m,
            kyy=bearing_stiffness_n_m,
            cxx=bearing_damping_n_s_m,
            cyy=bearing_damping_n_s_m,
            tag="iso_608_front",
        ),
        rs.BearingElement(
            n=node_map["bearing_rear"],
            kxx=bearing_stiffness_n_m,
            kyy=bearing_stiffness_n_m,
            cxx=bearing_damping_n_s_m,
            cyy=bearing_damping_n_s_m,
            tag="iso_608_rear",
        ),
    ]

    rotor = rs.Rotor(shaft_elements, disks, bearings)
    return rotor, node_map


def _is_forward(whirl_label: object) -> bool:
    if isinstance(whirl_label, str):
        return whirl_label.strip().lower().startswith("f")
    try:
        return float(whirl_label) > 0.0
    except (TypeError, ValueError):
        return True


def analyze_rotordynamics(
    spec: EngineSpec,
    mech: MechanicalEnvelope,
    bearing_stiffness_n_m: float = 1.5e7,
    bearing_damping_n_s_m: float = 250.0,
) -> RotordynamicsResult:
    """Compute undamped/damped critical speeds, Campbell diagram, and separation margin at 117k RPM."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        rotor, _ = build_kj66_rotor(
            spec,
            mech,
            bearing_stiffness_n_m=bearing_stiffness_n_m,
            bearing_damping_n_s_m=bearing_damping_n_s_m,
        )

        # Undamped/damped synchronous critical speeds (rad/s -> RPM); num_modes=16 captures 1st & 2nd bending
        cs = rotor.run_critical_speed(num_modes=16)
        wn_rpm = cs.wn(frequency_units="rpm")
        whirls = cs.whirl_direction

        fwd_crit: list[float] = []
        bwd_crit: list[float] = []
        for speed_rpm, wdir in zip(wn_rpm, whirls):
            val = float(speed_rpm)
            if not math.isfinite(val) or val <= 0.0:
                continue
            if _is_forward(wdir):
                fwd_crit.append(val)
            else:
                bwd_crit.append(val)
        fwd_crit.sort()
        bwd_crit.sort()

        # Separation margin around design speed (117,000 RPM) against forward synchronous critical speeds
        all_sync = fwd_crit if fwd_crit else sorted(float(x) for x in wn_rpm if math.isfinite(x) and x > 0)
        nearest_rpm = min(all_sync, key=lambda c: abs(c - spec.design_rpm)) if all_sync else None
        sep_margin_pct = (
            100.0 * abs(nearest_rpm - spec.design_rpm) / spec.design_rpm
            if nearest_rpm is not None
            else 100.0
        )

        # Campbell diagram across 0 .. 150,000 RPM
        speeds_rpm = np.linspace(0.0, 150000.0, 31)
        speeds_rad = speeds_rpm * 2.0 * math.pi / 60.0
        camp = rotor.run_campbell(speeds_rad, frequencies=6)
        # Convert damped whirl frequencies rad/s -> Hz
        camp_freqs_hz = (camp.wd / (2.0 * math.pi)).tolist()

        # Bearing stiffness sensitivity sweep (O-ring/housing compliance 2e6 .. 5e7 N/m)
        sweep_summary: list[dict[str, float]] = []
        for k_brg in [2.0e6, 5.0e6, 1.0e7, 1.5e7, 3.0e7, 5.0e7]:
            r_k, _ = build_kj66_rotor(spec, mech, bearing_stiffness_n_m=k_brg, bearing_damping_n_s_m=bearing_damping_n_s_m)
            cs_k = r_k.run_critical_speed(num_modes=16)
            wn_k = cs_k.wn(frequency_units="rpm")
            fw_k = sorted(
                float(s)
                for s, w in zip(wn_k, cs_k.whirl_direction)
                if math.isfinite(s) and s > 0 and _is_forward(w)
            )
            near_k = min(fw_k, key=lambda c: abs(c - spec.design_rpm)) if fw_k else 0.0
            margin_k = 100.0 * abs(near_k - spec.design_rpm) / spec.design_rpm if near_k > 0 else 100.0
            sweep_summary.append(
                {
                    "bearing_stiffness_n_m": k_brg,
                    "first_fwd_crit_rpm": fw_k[0] if len(fw_k) >= 1 else 0.0,
                    "second_fwd_crit_rpm": fw_k[1] if len(fw_k) >= 2 else 0.0,
                    "third_fwd_crit_rpm": fw_k[2] if len(fw_k) >= 3 else 0.0,
                    "nearest_crit_rpm": near_k,
                    "separation_margin_pct": margin_k,
                }
            )

    return RotordynamicsResult(
        bearing_stiffness_n_m=bearing_stiffness_n_m,
        bearing_damping_n_s_m=bearing_damping_n_s_m,
        design_rpm=spec.design_rpm,
        forward_critical_speeds_rpm=fwd_crit,
        backward_critical_speeds_rpm=bwd_crit,
        nearest_critical_rpm=nearest_rpm,
        separation_margin_pct=sep_margin_pct,
        meets_margin_requirement=sep_margin_pct >= spec.materials.min_critical_speed_margin_pct,
        campbell_speeds_rpm=[float(x) for x in speeds_rpm],
        campbell_forward_freqs_hz=[[float(v) for v in row] for row in camp_freqs_hz],
        stiffness_sweep_summary=sweep_summary,
    )


def plot_campbell_diagram(result: RotordynamicsResult, out_dir: str | Path) -> Path:
    """Save Campbell diagram and bearing-stiffness sensitivity plot."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    speeds_krpm = np.array(result.campbell_speeds_rpm) / 1e3
    freqs_hz = np.array(result.campbell_forward_freqs_hz)
    for m_idx in range(freqs_hz.shape[1]):
        ax1.plot(speeds_krpm, freqs_hz[:, m_idx], linewidth=1.6, label=f"Mode {m_idx + 1}")
    # 1X synchronous excitation line (RPM / 60 Hz)
    ax1.plot(speeds_krpm, speeds_krpm * 1e3 / 60.0, "k--", linewidth=1.5, label="1X Sync")
    ax1.axvline(result.design_rpm / 1e3, color="red", linestyle=":", label=f"Design ({result.design_rpm/1e3:.0f} kRPM)")
    ax1.axvspan(
        result.design_rpm * 0.85 / 1e3,
        result.design_rpm * 1.15 / 1e3,
        color="red",
        alpha=0.08,
        label="±15% Margin Band",
    )
    ax1.set_xlabel("Rotor Speed [kRPM]")
    ax1.set_ylabel("Whirl Frequency [Hz]")
    ax1.set_title(f"KJ-66 Campbell Diagram (k_brg = {result.bearing_stiffness_n_m:.1e} N/m)")
    ax1.set_ylim(0, 3500)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left")

    # Right panel: Bearing stiffness sensitivity
    ks = [d["bearing_stiffness_n_m"] / 1e6 for d in result.stiffness_sweep_summary]
    c1 = [d["first_fwd_crit_rpm"] / 1e3 for d in result.stiffness_sweep_summary]
    c2 = [d["second_fwd_crit_rpm"] / 1e3 for d in result.stiffness_sweep_summary]
    c3 = [d["third_fwd_crit_rpm"] / 1e3 for d in result.stiffness_sweep_summary]
    ax2.semilogx(ks, c1, "o-", label="1st Fwd Critical")
    ax2.semilogx(ks, c2, "s-", label="2nd Fwd Critical")
    ax2.semilogx(ks, c3, "^-", label="3rd Fwd Critical")
    ax2.axhline(result.design_rpm / 1e3, color="red", linestyle=":", label="Design 117 kRPM")
    ax2.axhspan(result.design_rpm * 0.85 / 1e3, result.design_rpm * 1.15 / 1e3, color="red", alpha=0.08)
    ax2.set_xlabel("Bearing Support Stiffness [MN/m]")
    ax2.set_ylabel("Critical Speed [kRPM]")
    ax2.set_title("Forward Critical Speeds vs. Bearing Stiffness")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig_path = out / "campbell_diagram.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path
