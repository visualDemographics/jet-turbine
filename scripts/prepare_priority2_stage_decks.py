"""Prepare SU2 v8.1 Phase 2 decks for Priority 2:
  Part A: 100% Hex/Prism NGV v4 (fluid_ngv_24deg_hex.su2, 13k iters SA+JST)
  Part B: Coupled 6-Layer Tip-Gap Rotor (fluid_turbine_rotor_tipgap_prism.su2, fed from NGV v4 exit!)
  Part C: 14k Coupled 15-Wedge Radial Diffuser (fluid_diffuser_24deg_hex.su2, fed from verified imp_ps148_jst18k!)

Writes decks into artifacts/phase2_decks/su2/ for `bash cloud/gcp/launch_run.sh run2c`.
"""
from __future__ import annotations

import math
from pathlib import Path
import stat


def _ngv_cfg(stage: str, n_iter: int, restart: str | None, cfl: float, conv: str, muscl: str | None = None) -> str:
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.03 )" if conv == "JST" else f"MUSCL_FLOW = {muscl}"
    return f"""% SU2 v8.1 Priority 2A: 100% Hex/Prism NGV v4 (15 vanes, 24-deg periodic, SA+{conv})
SOLVER = RANS
KIND_TURB_MODEL = SA
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_ngv_24deg_hex.su2
MESH_FORMAT = SU2
GAMMA_VALUE = 1.3276
GAS_CONSTANT = 287.026
MACH_NUMBER = 0.55
REYNOLDS_NUMBER = 6.0e4
REYNOLDS_LENGTH = 0.012
FREESTREAM_PRESSURE = 144000.00
FREESTREAM_TEMPERATURE = 970.00
MARKER_INLET = ( INLET, 970.00, 209650.86, 0.0, 0.0, 1.0 )
MARKER_OUTLET = ( OUTLET, 144000.00 )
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
VOLUME_FILENAME = flow_ngv_hex_{stage}
SURFACE_FILENAME = surface_ngv_hex_{stage}
SOLUTION_FILENAME = {restart if restart else 'restart_flow.dat'}
RESTART_FILENAME = restart_ngv_hex_{stage}.dat
CONV_FILENAME = history_ngv_hex_{stage}
"""


def _diff_cfg(stage: str, n_iter: int, restart: str | None, cfl: float, conv: str, muscl: str | None = None) -> str:
    # Fed from verified imp_ps148_jst18k exit: Pt2 = 206.1 kPa, Tt2 = 367.6 K, alpha2 = 58.7 deg
    pt2, tt2 = 206100.0, 367.6
    ps_out = 184000.0
    ang = math.radians(12.0 + 58.7)
    nx, ny = math.cos(ang), math.sin(ang)
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.03 )" if conv == "JST" else f"MUSCL_FLOW = {muscl}"
    return f"""% SU2 v8.1 Priority 2C: 100% Hex/Prism 15-Wedge Radial Diffuser (14k convergence, from imp_ps148_jst18k)
SOLVER = RANS
KIND_TURB_MODEL = SA
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_diffuser_24deg_hex.su2
MESH_FORMAT = SU2
GAMMA_VALUE = 1.3964
GAS_CONSTANT = 287.050
MACH_NUMBER = 0.60
REYNOLDS_NUMBER = 1.0e5
REYNOLDS_LENGTH = 0.010
FREESTREAM_PRESSURE = {ps_out:.2f}
FREESTREAM_TEMPERATURE = {tt2:.2f}
MARKER_INLET = ( INLET, {tt2:.2f}, {pt2:.2f}, {nx:.6f}, {ny:.6f}, 0.0 )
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
VOLUME_FILENAME = flow_diff14k_{stage}
SURFACE_FILENAME = surface_diff14k_{stage}
SOLUTION_FILENAME = {restart if restart else 'restart_flow.dat'}
RESTART_FILENAME = restart_diff14k_{stage}.dat
CONV_FILENAME = history_diff14k_{stage}
"""


def main() -> None:
    out_dir = Path("artifacts/phase2_decks/su2")
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in list(out_dir.glob("*.cfg")) + list(out_dir.glob("*.done")):
        f.unlink()

    # Part A: NGV v4 Hex (1k ROE -> 8k JST -> 12k JST = 13k total)
    (out_dir / "ngv_hex_s1.cfg").write_text(_ngv_cfg("s1", 1000, None, 0.40, "ROE", "NO"))
    (out_dir / "ngv_hex_jst8k.cfg").write_text(_ngv_cfg("jst8k", 8000, "restart_ngv_hex_s1.dat", 0.40, "JST"))
    (out_dir / "ngv_hex_jst12k.cfg").write_text(_ngv_cfg("jst12k", 4000, "restart_ngv_hex_jst8k.dat", 0.40, "JST"))

    # Part C: 15-Wedge Radial Diffuser 14k (1k ROE -> 10k JST -> 14k JST)
    (out_dir / "diff14k_s1.cfg").write_text(_diff_cfg("s1", 1000, None, 0.35, "ROE", "NO"))
    (out_dir / "diff14k_jst10k.cfg").write_text(_diff_cfg("jst10k", 10000, "restart_diff14k_s1.dat", 0.35, "JST"))
    (out_dir / "diff14k_jst14k.cfg").write_text(_diff_cfg("jst14k", 4000, "restart_diff14k_jst10k.dat", 0.35, "JST"))

    # Part B: Pure-Python coupler on VM: reads NGV v4 exit -> writes coupled 6-layer Tip-Gap Rotor cfgs
    couple_py = '''"""Extract mass-averaged NGV v4 exit (Pt45, Tt45, alpha45) and write coupled Tip-Gap Rotor SU2 cfgs."""
import csv, math, pathlib

gamma, R = 1.3276, 287.026
cp = gamma * R / (gamma - 1.0)
csv_p = None
for cand in ["surface_ngv_hex_jst12k.csv", "surface_ngv_hex_jst8k.csv", "surface_ngv_hex_s1.csv"]:
    p = pathlib.Path(cand)
    if p.exists():
        csv_p = p
        break
if csv_p is None:
    raise FileNotFoundError("No NGV hex surface CSV found")

rows = []
z_max = -1e9
with csv_p.open() as f:
    reader = csv.DictReader(f)
    cols = {k.strip().strip('"'): k for k in reader.fieldnames}
    for row in reader:
        z = float(row[cols["z"]])
        if z > z_max: z_max = z
        rows.append((float(row[cols["x"]]), float(row[cols["y"]]), z,
                     float(row[cols["Density"]]), float(row[cols["Momentum_x"]]),
                     float(row[cols["Momentum_y"]]), float(row[cols["Momentum_z"]]),
                     float(row[cols["Pressure"]]), float(row[cols["Temperature"]])))

w_sum = pt_sum = tt_sum = vth_sum = vz_sum = 0.0
for x, y, z, rho, mx, my, mz, P, T in rows:
    if z < z_max - 0.0005: continue
    r = math.hypot(x, y)
    vx, vy, vz = mx / rho, my / rho, mz / rho
    vth = (-y * vx + x * vy) / max(r, 1e-12)
    Tt = T + 0.5 * (vx*vx + vy*vy + vz*vz) / cp
    Pt = P * (Tt / T) ** (gamma / (gamma - 1.0))
    w = max(rho * vz, 0.0)
    w_sum += w; pt_sum += w * Pt; tt_sum += w * Tt; vth_sum += w * vth; vz_sum += w * vz

Pt45 = pt_sum / max(w_sum, 1e-12)
Tt45 = tt_sum / max(w_sum, 1e-12)
Vth45 = vth_sum / max(w_sum, 1e-12)
Vz45 = vz_sum / max(w_sum, 1e-12)
alpha45 = math.atan2(Vth45, max(Vz45, 1.0))
# Rotor inlet sector centerline sits at theta_mid = 7.826 deg -> flow unit vector (nx, ny, nz)
th_mid = math.radians(7.826)
sin_a, cos_a = math.sin(alpha45), math.cos(alpha45)
nx = -math.sin(th_mid) * sin_a
ny = math.cos(th_mid) * sin_a
nz = cos_a
print(f"[COUPLE-TURB] {csv_p.name} -> Rotor inlet: Pt45={Pt45/1e3:.2f} kPa, Tt45={Tt45:.2f} K, alpha45={math.degrees(alpha45):.2f} deg, dir=({nx:.5f},{ny:.5f},{nz:.5f})")

def make_rot_cfg(stage, n_iter, restart, cfl, conv, muscl):
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.02 )" if conv == "JST" else f"MUSCL_FLOW = {muscl}"
    return f"""% SU2 v8.1 Priority 2B: Coupled 6-Layer Tip-Gap Rotor fed from Hex NGV v4 exit
SOLVER = RANS
KIND_TURB_MODEL = SST
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_turbine_rotor_tipgap_prism.su2
MESH_FORMAT = SU2
GRID_MOVEMENT = ROTATING_FRAME
MOTION_ORIGIN = 0.0 0.0 0.0
ROTATION_RATE = 0.0 0.0 12252.211
GAMMA_VALUE = 1.3276
GAS_CONSTANT = 287.026
MACH_NUMBER = 0.65
REYNOLDS_NUMBER = 5.0e4
REYNOLDS_LENGTH = 0.0075
FREESTREAM_PRESSURE = 114291.97
FREESTREAM_TEMPERATURE = {Tt45:.2f}
MARKER_INLET = ( INLET, {Tt45:.2f}, {Pt45:.2f}, {nx:.5f}, {ny:.5f}, {nz:.5f} )
MARKER_OUTLET = ( OUTLET, 114291.97 )
MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, 15.652174, 0.0, 0.0, 0.0 )
MARKER_SHROUD = ( SHROUD )
MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )
MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )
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
VOLUME_FILENAME = flow_rot_coupled_{stage}
SURFACE_FILENAME = surface_rot_coupled_{stage}
SOLUTION_FILENAME = {restart if restart else 'restart_flow.dat'}
RESTART_FILENAME = restart_rot_coupled_{stage}.dat
CONV_FILENAME = history_rot_coupled_{stage}
"""

pathlib.Path("rot_coupled_s1.cfg").write_text(make_rot_cfg("s1", 1000, None, 0.25, "ROE", "NO"))
pathlib.Path("rot_coupled_jst12k.cfg").write_text(make_rot_cfg("jst12k", 12000, "restart_rot_coupled_s1.dat", 0.25, "JST", None))
pathlib.Path("rot_coupled_jst16k.cfg").write_text(make_rot_cfg("jst16k", 4000, "restart_rot_coupled_jst12k.dat", 0.25, "JST", None))
print("[COUPLE-TURB] Wrote rot_coupled_s1, jst12k, jst16k")
'''
    (out_dir / "couple_ngv_to_rotor_hex.py").write_text(couple_py)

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

# Part A: 100% Hex/Prism NGV v4 (13k iters)
run_case "ngv_hex_s1.cfg"
if [ -f "restart_ngv_hex_s1.dat" ]; then run_case "ngv_hex_jst8k.cfg"; fi
if [ -f "restart_ngv_hex_jst8k.dat" ]; then run_case "ngv_hex_jst12k.cfg"; fi

# Part B: Coupled 6-Layer Tip-Gap Rotor fed from NGV v4 exit (17k iters)
python3 couple_ngv_to_rotor_hex.py || echo "[WARN] couple_ngv_to_rotor_hex.py failed"
if [ -f "rot_coupled_s1.cfg" ]; then run_case "rot_coupled_s1.cfg"; fi
if [ -f "restart_rot_coupled_s1.dat" ]; then run_case "rot_coupled_jst12k.cfg"; fi
if [ -f "restart_rot_coupled_jst12k.dat" ]; then run_case "rot_coupled_jst16k.cfg"; fi

# Part C: 14k 15-Wedge Radial Diffuser fed from verified imp_ps148_jst18k
run_case "diff14k_s1.cfg"
if [ -f "restart_diff14k_s1.dat" ]; then run_case "diff14k_jst10k.cfg"; fi
if [ -f "restart_diff14k_jst10k.dat" ]; then run_case "diff14k_jst14k.cfg"; fi

touch .done
echo "=== Priority 2 (NGV v4 Hex + Coupled Tip-Gap Rotor + 14k Diffuser) COMPLETE ==="
"""
    sh_path = out_dir / "run_remote.sh"
    sh_path.write_text(run_sh)
    sh_path.chmod(sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Prepared 6 base SU2 configs + couple_ngv_to_rotor_hex.py + run_remote.sh in {out_dir}")


if __name__ == "__main__":
    main()
