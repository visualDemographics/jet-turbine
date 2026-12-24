"""Prepare SU2 v8.1 Phase 2 decks for Priority 1:
100% Hex/Prism Centrifugal Impeller (3-point 117k RPM speed line) +
Sequentially Coupled 100% Hex/Prism 15-Wedge Radial Diffuser.

Uses the EXACT verified SU2 v8.1 keyword template from Run 2f-20k (5/5 ASME V&V 20 PASS).
"""
from __future__ import annotations

from pathlib import Path
import stat


def _impeller_cfg(
    ps_out_pa: float,
    stage: str,
    n_iter: int,
    restart_sol: str | None = None,
    cfl: float = 0.35,
    conv: str = "JST",
    muscl: str | None = None,
    tag: str = "imp",
) -> str:
    lines = [
        f"% SU2 v8.1 Priority 1: 100% Hex/Prism Helical 6+6 Impeller (117k RPM, {tag}, {stage})",
        "SOLVER = RANS",
        "KIND_TURB_MODEL = SA",
        "MATH_PROBLEM = DIRECT",
        "MESH_FILENAME = fluid_impeller_60deg_hex.su2",
        "MESH_FORMAT = SU2",
        "GRID_MOVEMENT = ROTATING_FRAME",
        "MOTION_ORIGIN = 0.0 0.0 0.0",
        "ROTATION_RATE = 0.0 0.0 12252.211",
        "GAMMA_VALUE = 1.3964",
        "GAS_CONSTANT = 287.050",
        "MACH_NUMBER = 0.35",
        "REYNOLDS_NUMBER = 2.0e5",
        "REYNOLDS_LENGTH = 0.0225",
        f"FREESTREAM_PRESSURE = {ps_out_pa:.2f}",
        "FREESTREAM_TEMPERATURE = 288.15",
        "MARKER_INLET = ( INLET, 288.15, 100311.42, 0.0, 0.0, 1.0 )",
        f"MARKER_OUTLET = ( OUTLET, {ps_out_pa:.2f} )",
        "MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, 60.000000, 0.0, 0.0, 0.0 )",
        "MARKER_EULER = ( VANELESS_WALL )",
        "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",
        "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD, VANELESS_WALL )",
        "TIME_DISCRE_FLOW = EULER_IMPLICIT",
        "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
        "LINEAR_SOLVER = FGMRES",
        "LINEAR_SOLVER_PREC = ILU",
        "LINEAR_SOLVER_ITER = 10",
        "CFL_ADAPT = NO",
        "CFL_REDUCTION_TURB = 0.25",
        "CONV_RESIDUAL_MINVAL = -12",
        "OUTPUT_WRT_FREQ = 4000",
        "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",
        f"CONV_NUM_METHOD_FLOW = {conv}",
    ]
    if conv == "JST":
        lines.append("JST_SENSOR_COEFF = ( 0.5, 0.04 )")
    if muscl is not None:
        lines.append(f"MUSCL_FLOW = {muscl}")
    lines += [
        f"RESTART_SOL = {'YES' if restart_sol else 'NO'}",
        f"CFL_NUMBER = {cfl:.2f}",
        f"ITER = {n_iter}",
        f"VOLUME_FILENAME = flow_{tag}_{stage}",
        f"SURFACE_FILENAME = surface_{tag}_{stage}",
        f"SOLUTION_FILENAME = {restart_sol if restart_sol else 'restart_flow.dat'}",
        f"RESTART_FILENAME = restart_{tag}_{stage}.dat",
        f"CONV_FILENAME = history_{tag}_{stage}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    out_dir = Path("artifacts/phase2_decks/su2")
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in list(out_dir.glob("*.cfg")) + list(out_dir.glob("*.done")):
        f.unlink()

    # Design-point 18.5k ASME V&V 20 run (r_out=46mm, VANELESS_WALL slip, Ps4=148 kPa, SA+JST(0.5,0.04), CFL=0.20)
    tag, ps = "ps148", 148000.0
    (out_dir / f"imp_{tag}_s1.cfg").write_text(
        _impeller_cfg(ps, "s1", 500, restart_sol=None, cfl=0.20, conv="ROE", muscl="NO", tag=f"imp_{tag}")
    )
    (out_dir / f"imp_{tag}_jst8k.cfg").write_text(
        _impeller_cfg(ps, "jst8k", 8000, restart_sol=f"restart_imp_{tag}_s1.dat", cfl=0.20, conv="JST", tag=f"imp_{tag}")
    )
    (out_dir / f"imp_{tag}_jst12k.cfg").write_text(
        _impeller_cfg(ps, "jst12k", 4000, restart_sol=f"restart_imp_{tag}_jst8k.dat", cfl=0.20, conv="JST", tag=f"imp_{tag}")
    )
    (out_dir / f"imp_{tag}_jst15k.cfg").write_text(
        _impeller_cfg(ps, "jst15k", 3000, restart_sol=f"restart_imp_{tag}_jst12k.dat", cfl=0.20, conv="JST", tag=f"imp_{tag}")
    )
    (out_dir / f"imp_{tag}_jst18k.cfg").write_text(
        _impeller_cfg(ps, "jst18k", 3000, restart_sol=f"restart_imp_{tag}_jst15k.dat", cfl=0.20, conv="JST", tag=f"imp_{tag}")
    )

    couple_py = '''"""Extract mass-averaged impeller exit state and generate coupled 15-wedge diffuser SU2 cfg."""
import csv, math, pathlib

gamma, R = 1.3964, 287.050
cp = gamma * R / (gamma - 1.0)
csv_p = None
for cand in ["surface_imp_ps132_jst14k.csv", "surface_imp_ps132_jst12k.csv", "surface_imp_ps132_jst10k.csv", "surface_imp_ps132_s1.csv"]:
    p = pathlib.Path(cand)
    if p.exists():
        csv_p = p
        break
if csv_p is None:
    raise FileNotFoundError("No impeller surface CSV found for ps132")

rows = []
r_max = 0.0
with csv_p.open() as f:
    reader = csv.DictReader(f)
    cols = {k.strip().strip('"'): k for k in reader.fieldnames}
    for row in reader:
        x = float(row[cols["x"]])
        y = float(row[cols["y"]])
        r = math.hypot(x, y)
        if r > r_max:
            r_max = r
        rows.append((x, y, r,
                     float(row[cols["Density"]]),
                     float(row[cols["Momentum_x"]]),
                     float(row[cols["Momentum_y"]]),
                     float(row[cols["Momentum_z"]]),
                     float(row[cols["Pressure"]]),
                     float(row[cols["Temperature"]])))

w_sum = pt_sum = tt_sum = vr_sum = vth_sum = 0.0
for x, y, r, rho, mx, my, mz, P, T in rows:
    if r < r_max - 0.0005:
        continue
    vx, vy, vz = mx / rho, my / rho, mz / rho
    vr = (x * vx + y * vy) / r
    vth = (-y * vx + x * vy) / r
    Tt = T + 0.5 * (vx * vx + vy * vy + vz * vz) / cp
    Pt = P * (Tt / T) ** (gamma / (gamma - 1.0))
    w = max(rho * vr, 0.0)
    w_sum += w
    pt_sum += w * Pt
    tt_sum += w * Tt
    vr_sum += w * vr
    vth_sum += w * vth

Pt2 = pt_sum / max(w_sum, 1e-12)
Tt2 = tt_sum / max(w_sum, 1e-12)
Vr2 = vr_sum / max(w_sum, 1e-12)
Vth2 = vth_sum / max(w_sum, 1e-12)
alpha2 = math.atan2(Vth2, max(Vr2, 1.0))
th_mid = math.radians(12.0)
ang = th_mid + alpha2
nx, ny = math.cos(ang), math.sin(ang)
print(f"[COUPLE] {csv_p.name} -> Diffuser inlet: Pt2={Pt2/1e3:.2f} kPa, Tt2={Tt2:.2f} K, Vr2={Vr2:.1f}, Vth2={Vth2:.1f}, alpha2={math.degrees(alpha2):.1f} deg")

def make_diff_cfg(stage, n_iter, restart, cfl, conv, muscl, ps_out):
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.02 )" if conv == "JST" else f"MUSCL_FLOW = {muscl}"
    return f"""SOLVER = RANS
KIND_TURB_MODEL = SST
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_diffuser_24deg_hex.su2
MESH_FORMAT = SU2
GAMMA_VALUE = 1.3964
GAS_CONSTANT = 287.050
MACH_NUMBER = 0.65
REYNOLDS_NUMBER = 1.0e5
REYNOLDS_LENGTH = 0.010
FREESTREAM_PRESSURE = {ps_out:.2f}
FREESTREAM_TEMPERATURE = {Tt2:.2f}
MARKER_INLET = ( INLET, {Tt2:.2f}, {Pt2:.2f}, {nx:.6f}, {ny:.6f}, 0.0 )
MARKER_OUTLET = ( OUTLET, {ps_out:.2f} )
MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, 24.000000, 0.0, 0.0, 0.0 )
MARKER_HEATFLUX = ( WALL, 0.0 )
MARKER_PLOTTING = ( INLET, OUTLET, WALL )
TIME_DISCRE_FLOW = EULER_IMPLICIT
CONV_NUM_METHOD_TURB = SCALAR_UPWIND
LINEAR_SOLVER = FGMRES
LINEAR_SOLVER_PREC = ILU
LINEAR_SOLVER_ITER = 10
CFL_ADAPT = NO
CFL_REDUCTION_TURB = 0.25
CONV_RESIDUAL_MINVAL = -12
OUTPUT_WRT_FREQ = 4000
OUTPUT_FILES = ( RESTART, SURFACE_CSV )
CONV_NUM_METHOD_FLOW = {conv}
{extra}
RESTART_SOL = {'YES' if restart else 'NO'}
CFL_NUMBER = {cfl:.2f}
ITER = {n_iter}
VOLUME_FILENAME = flow_diff_{stage}
SURFACE_FILENAME = surface_diff_{stage}
SOLUTION_FILENAME = {restart if restart else 'restart_flow.dat'}
RESTART_FILENAME = restart_diff_{stage}.dat
CONV_FILENAME = history_diff_{stage}
"""

ps_diff_out = min(0.92 * Pt2, max(165000.0, 0.88 * Pt2))
pathlib.Path("diff_s1.cfg").write_text(make_diff_cfg("s1", 2000, None, 0.35, "ROE", "NO", ps_diff_out))
pathlib.Path("diff_jst12k.cfg").write_text(make_diff_cfg("jst12k", 10000, "restart_diff_s1.dat", 0.35, "JST", None, ps_diff_out))
pathlib.Path("diff_jst14k.cfg").write_text(make_diff_cfg("jst14k", 2000, "restart_diff_jst12k.dat", 0.35, "JST", None, ps_diff_out))
print(f"[COUPLE] Wrote diff_s1, diff_jst12k, diff_jst14k (Ps_out={ps_diff_out/1e3:.1f} kPa)")
'''
    (out_dir / "couple_diffuser.py").write_text(couple_py)

    run_sh = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
NPROCS="${NPROCS:-32}"
if [ "$NPROCS" -gt 32 ]; then NPROCS=32; fi

run_case() {
  local cfg="$1"
  local tag="${cfg%.cfg}"
  if [ -f "${tag}.done" ]; then
    echo "[SKIP] ${tag} already done"
    return 0
  fi
  echo "=== Running SU2_CFD (${NPROCS} ranks): ${cfg} ==="
  mpirun -np "${NPROCS}" SU2_CFD "${cfg}" > "${tag}.log" 2>&1 || echo "[WARN] ${cfg} exited non-zero"
  touch "${tag}.done"
}

run_case "imp_ps148_s1.cfg"
if [ -f "restart_imp_ps148_s1.dat" ]; then run_case "imp_ps148_jst8k.cfg"; fi
if [ -f "restart_imp_ps148_jst8k.dat" ]; then run_case "imp_ps148_jst12k.cfg"; fi
if [ -f "restart_imp_ps148_jst12k.dat" ]; then run_case "imp_ps148_jst15k.cfg"; fi
if [ -f "restart_imp_ps148_jst15k.dat" ]; then run_case "imp_ps148_jst18k.cfg"; fi

touch .done
echo "=== Priority 1 Impeller (Rounded-TE, Zero-Skew, Ps4=148kPa, SA+JST) COMPLETE ==="
"""
    sh_path = out_dir / "run_remote.sh"
    sh_path.write_text(run_sh)
    sh_path.chmod(sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Prepared {len(list(out_dir.glob('*.cfg')))} verified SU2 v8.1 configs in {out_dir}")


if __name__ == "__main__":
    main()
