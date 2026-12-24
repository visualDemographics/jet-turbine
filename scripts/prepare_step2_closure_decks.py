"""Prepare SU2 v8.1 Step 2 Final Stage-Closure Decks (all 100% hex/prism, 0-tet):
  Part A: Truncated r=35.5mm 6-layer 0.20mm tip-gap impeller (Ps=158, 166 kPa -> bracket 0.220 kg/s)
  Part B: Matched 15-wedge radial diffuser (SST+JST, fed from Part A's ~0.220 kg/s discharge)
  Part C: Fixed Hex/Prism NGV v4 (SST+JST, MACH_NUMBER=0.05 quiescent init -> eliminates -328 m/s crossflow blast!)
  Part D: Coupled 6-layer tip-gap turbine rotor (SST+JST, fed from Part C's actual NGV discharge)

Copies required meshes and writes all configs + couplers + run_remote.sh into artifacts/phase2_decks/su2/.
"""
from __future__ import annotations

import shutil
import stat
from pathlib import Path


def _imp_cfg(tag: str, ps_pa: float, stage: str, n_iter: int, restart: str | None, cfl: float, conv: str, jst_d4: float = 0.03) -> str:
    extra = f"JST_SENSOR_COEFF = ( 0.5, {jst_d4:.2f} )" if conv == "JST" else "MUSCL_FLOW = NO"
    return f"""% SU2 v8.1 Step 2A: r=35.5mm 6-Layer 0.20mm Tip-Gap Impeller (Ps={ps_pa/1e3:.0f} kPa, SA+{conv})
SOLVER = RANS
KIND_TURB_MODEL = SA
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_impeller_60deg_r355_tipgap.su2
MESH_FORMAT = SU2
GRID_MOVEMENT = ROTATING_FRAME
MOTION_ORIGIN = 0.0 0.0 0.0
ROTATION_RATE = 0.0 0.0 12252.211
GAMMA_VALUE = 1.4000
GAS_CONSTANT = 287.050
INIT_OPTION = TD_CONDITIONS
MACH_NUMBER = 0.05
REYNOLDS_NUMBER = 1.5e5
REYNOLDS_LENGTH = 0.033
FREESTREAM_PRESSURE = {ps_pa:.2f}
FREESTREAM_TEMPERATURE = 288.15
MARKER_INLET = ( INLET, 288.15, 101325.00, 0.0, 0.0, 1.0 )
MARKER_OUTLET = ( OUTLET, {ps_pa:.2f} )
MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, 60.000000, 0.0, 0.0, 0.0 )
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
VOLUME_FILENAME = flow_{tag}_{stage}
SURFACE_FILENAME = surface_{tag}_{stage}
SOLUTION_FILENAME = {restart if restart else 'restart_flow.dat'}
RESTART_FILENAME = restart_{tag}_{stage}.dat
CONV_FILENAME = history_{tag}_{stage}
"""


def _ngv_cfg(stage: str, n_iter: int, restart: str | None, cfl: float, conv: str) -> str:
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.02 )" if conv == "JST" else "MUSCL_FLOW = NO"
    return f"""% SU2 v8.1 Step 2C: 100% Hex/Prism NGV v4 (SST+{conv}, MACH=0.05 quiescent init)
SOLVER = RANS
KIND_TURB_MODEL = SST
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_ngv_24deg_hex.su2
MESH_FORMAT = SU2
GAMMA_VALUE = 1.3276
GAS_CONSTANT = 287.026
INIT_OPTION = TD_CONDITIONS
MACH_NUMBER = 0.05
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


COUPLE_IMP_TO_DIFF_PY = '''"""Pick the r=35.5mm tip-gap impeller point closest to 0.220 kg/s via true signed radial flux,
and write matched 15-wedge radial diffuser SU2 cfgs (SST+JST, 9k total iters)."""
import csv, math, pathlib

gamma, R = 1.4000, 287.050
cp = gamma * R / (gamma - 1.0)
omega = 12252.211

def parse_outlet_faces(mesh_path):
    lines = pathlib.Path(mesh_path).read_text().splitlines()
    coords = None; faces = []; i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("NPOIN="):
            n = int(s.split("=")[1].split()[0])
            coords = [tuple(map(float, lines[i+1+k].split()[:3])) for k in range(n)]
            i += n + 1; continue
        if s == "MARKER_TAG= OUTLET":
            nm = int(lines[i+1].split("=")[1].strip())
            faces = [[int(x) for x in lines[i+2+k].split()[1:]] for k in range(nm)]
            break
        i += 1
    return coords, faces

def eval_imp_exit(csv_path, coords, faces):
    data = {}
    with pathlib.Path(csv_path).open() as f:
        rdr = csv.DictReader(f)
        cols = {k.strip().strip('"'): k for k in rdr.fieldnames}
        for row in rdr:
            pid = int(float(row[cols["PointID"]]))
            rho = float(row[cols["Density"]])
            mx, my, mz = float(row[cols["Momentum_x"]]), float(row[cols["Momentum_y"]]), float(row[cols["Momentum_z"]])
            P = float(row[cols["Pressure"]])
            data[pid] = (rho, mx, my, mz, P)
    mdot = pt_w = tt_w = vr_w = vth_w = 0.0
    for nds in faces:
        if any(nd not in data for nd in nds): continue
        pts = [coords[nd] for nd in nds]
        cx = sum(p[0] for p in pts)/len(pts); cy = sum(p[1] for p in pts)/len(pts)
        r = math.hypot(cx, cy)
        rx, ry = cx/r, cy/r
        def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
        def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
        nvec = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))
        if len(nds) == 4:
            n2 = cross(sub(pts[2], pts[0]), sub(pts[3], pts[0]))
            nvec = (0.5*(nvec[0]+n2[0]), 0.5*(nvec[1]+n2[1]), 0.5*(nvec[2]+n2[2]))
        else:
            nvec = (0.5*nvec[0], 0.5*nvec[1], 0.5*nvec[2])
        if nvec[0]*rx + nvec[1]*ry < 0:
            nvec = (-nvec[0], -nvec[1], -nvec[2])
        rho = sum(data[nd][0] for nd in nds)/len(nds)
        mx = sum(data[nd][1] for nd in nds)/len(nds)
        my = sum(data[nd][2] for nd in nds)/len(nds)
        mz = sum(data[nd][3] for nd in nds)/len(nds)
        P = sum(data[nd][4] for nd in nds)/len(nds)
        dm = mx*nvec[0] + my*nvec[1] + mz*nvec[2]
        mdot += dm
        if dm > 0:
            vx, vy, vz = mx/rho, my/rho, mz/rho
            T = P / (rho * R)
            Tt = T + 0.5*(vx*vx + vy*vy + vz*vz)/cp
            Pt = P * (Tt / T)**(gamma/(gamma - 1.0))
            vr = rx*vx + ry*vy
            vth = -ry*vx + rx*vy
            pt_w += dm*Pt; tt_w += dm*Tt; vr_w += dm*vr; vth_w += dm*vth
    mdot_full = 6.0 * mdot
    w = max(mdot, 1e-12)
    Pt2 = pt_w / w; Tt2 = tt_w / w
    alpha2 = math.degrees(math.atan2(vth_w / w, max(vr_w / w, 1.0)))
    return mdot_full, Pt2, Tt2, alpha2

coords, faces = parse_outlet_faces("fluid_impeller_60deg_r355_tipgap.su2")
cands = []
for tag in ["imp_gap_ps148", "imp_gap_ps156"]:
    for st in ["jst14k", "jst8k", "s1"]:
        p = pathlib.Path(f"surface_{tag}_{st}.csv")
        if p.exists():
            m, pt, tt, al = eval_imp_exit(p, coords, faces)
            print(f"[COUPLE-COMP] {p.name}: mdot={m:.4f} kg/s, Pt2={pt/1e3:.2f} kPa, Tt2={tt:.2f} K, alpha2={al:.2f} deg")
            if m > 0.05 and pt > 120000.0:
                cands.append((abs(m - 0.220), p.name, m, pt, tt, al))
            break

if not cands:
    raise RuntimeError("No valid impeller exit CSV found for diffuser coupling")
cands.sort()
_, best_name, m_b, pt2, tt2, alpha2 = cands[0]
# Diffuser inlet sector centerline is at theta=12 deg; target static recovery Ps_out = 0.88 * Pt2
ps_out = 0.88 * pt2
ang = math.radians(12.0 + alpha2)
nx, ny = math.cos(ang), math.sin(ang)
print(f"[COUPLE-COMP] Selected {best_name} (mdot={m_b:.4f} kg/s) -> Diffuser: Pt2={pt2/1e3:.2f} kPa, Tt2={tt2:.2f} K, alpha2={alpha2:.2f} deg, Ps_out={ps_out/1e3:.2f} kPa")

def make_diff_cfg(stage, n_iter, restart, cfl, conv):
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.02 )" if conv == "JST" else "MUSCL_FLOW = NO"
    return f"""% SU2 v8.1 Step 2B: Matched 15-Wedge Radial Diffuser (SST+{conv}, fed from {best_name})
SOLVER = RANS
KIND_TURB_MODEL = SST
MATH_PROBLEM = DIRECT
MESH_FILENAME = fluid_diffuser_24deg_hex.su2
MESH_FORMAT = SU2
GAMMA_VALUE = 1.3964
GAS_CONSTANT = 287.050
INIT_OPTION = TD_CONDITIONS
MACH_NUMBER = 0.05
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
VOLUME_FILENAME = flow_diff_matched_{stage}
SURFACE_FILENAME = surface_diff_matched_{stage}
SOLUTION_FILENAME = {restart if restart else 'restart_flow.dat'}
RESTART_FILENAME = restart_diff_matched_{stage}.dat
CONV_FILENAME = history_diff_matched_{stage}
"""

pathlib.Path("diff_matched_s1.cfg").write_text(make_diff_cfg("s1", 1000, None, 0.30, "ROE"))
pathlib.Path("diff_matched_jst8k.cfg").write_text(make_diff_cfg("jst8k", 8000, "restart_diff_matched_s1.dat", 0.35, "JST"))
print("[COUPLE-COMP] Wrote diff_matched_s1.cfg and diff_matched_jst8k.cfg")
'''


COUPLE_NGV_TO_ROTOR_PY = '''"""Extract true signed-flux mass-averaged NGV v4 exit (Pt45, Tt45, alpha45)
and write coupled 6-Layer Tip-Gap Rotor SU2 cfgs (SST+JST, 17k total iters)."""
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
        rho = float(row[cols["Density"]])
        P = float(row[cols["Pressure"]])
        T = P / (rho * R)
        rows.append((float(row[cols["x"]]), float(row[cols["y"]]), z,
                     rho, float(row[cols["Momentum_x"]]),
                     float(row[cols["Momentum_y"]]), float(row[cols["Momentum_z"]]), P, T))

w_sum = pt_sum = tt_sum = vth_sum = vz_sum = 0.0
for x, y, z, rho, mx, my, mz, P, T in rows:
    if z < z_max - 0.0005: continue
    r = math.hypot(x, y)
    vx, vy, vz = mx / rho, my / rho, mz / rho
    vth = (-y * vx + x * vy) / max(r, 1e-12)
    Tt = T + 0.5 * (vx*vx + vy*vy + vz*vz) / cp
    Pt = P * (Tt / T) ** (gamma / (gamma - 1.0))
    w = rho * vz
    if w > 0.0:
        w_sum += w; pt_sum += w * Pt; tt_sum += w * Tt; vth_sum += w * vth; vz_sum += w * vz

Pt45 = pt_sum / max(w_sum, 1e-12)
Tt45 = tt_sum / max(w_sum, 1e-12)
Vth45 = vth_sum / max(w_sum, 1e-12)
Vz45 = vz_sum / max(w_sum, 1e-12)
alpha45_deg = math.degrees(math.atan2(Vth45, max(Vz45, 1.0)))
print(f"[COUPLE-TURB] {csv_p.name} -> Pt45={Pt45/1e3:.2f} kPa, Tt45={Tt45:.2f} K, Vz={Vz45:.1f} m/s, alpha45={alpha45_deg:.2f} deg")
if alpha45_deg < 35.0 or Vz45 < 50.0:
    raise RuntimeError(f"NGV exit sanity gate failed (alpha45={alpha45_deg:.2f} deg, Vz={Vz45:.1f} m/s) - skipping coupled rotor")

alpha45 = math.radians(alpha45_deg)
th_mid = math.radians(7.826)
sin_a, cos_a = math.sin(alpha45), math.cos(alpha45)
nx = -math.sin(th_mid) * sin_a
ny = math.cos(th_mid) * sin_a
nz = cos_a

def make_rot_cfg(stage, n_iter, restart, cfl, conv):
    extra = "JST_SENSOR_COEFF = ( 0.5, 0.02 )" if conv == "JST" else "MUSCL_FLOW = NO"
    return f"""% SU2 v8.1 Step 2D: Coupled 6-Layer Tip-Gap Rotor fed from Hex NGV v4 exit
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
INIT_OPTION = TD_CONDITIONS
MACH_NUMBER = 0.05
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

pathlib.Path("rot_coupled_s1.cfg").write_text(make_rot_cfg("s1", 1000, None, 0.25, "ROE"))
pathlib.Path("rot_coupled_jst12k.cfg").write_text(make_rot_cfg("jst12k", 12000, "restart_rot_coupled_s1.dat", 0.25, "JST"))
pathlib.Path("rot_coupled_jst16k.cfg").write_text(make_rot_cfg("jst16k", 4000, "restart_rot_coupled_jst12k.dat", 0.25, "JST"))
print("[COUPLE-TURB] Wrote rot_coupled_s1, jst12k, jst16k")
'''


def main() -> None:
    out_dir = Path("artifacts/phase2_decks/su2")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean old configs & done markers (keep directory clean)
    for pat in ["*.cfg", "*.done", "*.py", "*.sh"]:
        for f in out_dir.glob(pat):
            f.unlink()

    # Copy the 4 required 100% hex/prism meshes into artifacts/phase2_decks/su2/
    required_meshes = {
        "fluid_impeller_60deg_r355_tipgap.su2": Path("artifacts/mesh/fluid_impeller_60deg_r355_tipgap.su2"),
        "fluid_diffuser_24deg_hex.su2": Path("artifacts/mesh/fluid_diffuser_24deg_hex.su2"),
        "fluid_ngv_24deg_hex.su2": Path("artifacts/mesh/fluid_ngv_24deg_hex.su2"),
        "fluid_turbine_rotor_tipgap_prism.su2": Path("artifacts/phase2_results/run2c_run2f_tipgap_20k_PASS/su2/fluid_turbine_rotor_tipgap_prism.su2"),
    }
    for name, src in required_meshes.items():
        if not src.exists():
            alt = out_dir / name
            if alt.exists():
                continue
            raise FileNotFoundError(f"Required mesh missing: {src}")
        shutil.copy2(src, out_dir / name)

    # Part A: Two tip-gap impeller back-pressure points (Ps=148, 156 kPa to bracket 0.220 kg/s with 0.20mm tip gap)
    for tag, ps in [("imp_gap_ps148", 148000.0), ("imp_gap_ps156", 156000.0)]:
        (out_dir / f"{tag}_s1.cfg").write_text(_imp_cfg(tag, ps, "s1", 1000, None, 0.25, "ROE"))
        (out_dir / f"{tag}_jst8k.cfg").write_text(_imp_cfg(tag, ps, "jst8k", 8000, f"restart_{tag}_s1.dat", 0.35, "JST", 0.03))
        (out_dir / f"{tag}_jst14k.cfg").write_text(_imp_cfg(tag, ps, "jst14k", 6000, f"restart_{tag}_jst8k.dat", 0.35, "JST", 0.02))

    # Part C: Fixed Hex/Prism NGV v4 (SST+JST, MACH=0.05, 13k total)
    (out_dir / "ngv_hex_s1.cfg").write_text(_ngv_cfg("s1", 1000, None, 0.25, "ROE"))
    (out_dir / "ngv_hex_jst8k.cfg").write_text(_ngv_cfg("jst8k", 8000, "restart_ngv_hex_s1.dat", 0.25, "JST"))
    (out_dir / "ngv_hex_jst12k.cfg").write_text(_ngv_cfg("jst12k", 4000, "restart_ngv_hex_jst8k.dat", 0.25, "JST"))

    # Part B & D couplers
    (out_dir / "couple_imp_to_diff.py").write_text(COUPLE_IMP_TO_DIFF_PY)
    (out_dir / "couple_ngv_to_rotor_hex.py").write_text(COUPLE_NGV_TO_ROTOR_PY)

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

# Part A: Truncated r=35.5mm 6-layer tip-gap impeller (Ps=148, 156 kPa)
for tag in imp_gap_ps148 imp_gap_ps156; do
  run_case "${tag}_s1.cfg"
  if [ -f "restart_${tag}_s1.dat" ]; then run_case "${tag}_jst8k.cfg"; fi
  if [ -f "restart_${tag}_jst8k.dat" ]; then run_case "${tag}_jst14k.cfg"; fi
done

# Part B: Matched 15-wedge radial diffuser (SST+JST)
python3 couple_imp_to_diff.py || echo "[WARN] couple_imp_to_diff.py failed"
if [ -f "diff_matched_s1.cfg" ]; then run_case "diff_matched_s1.cfg"; fi
if [ -f "restart_diff_matched_s1.dat" ]; then run_case "diff_matched_jst8k.cfg"; fi

# Part C: Fixed Hex/Prism NGV v4 (SST+JST, MACH=0.05)
run_case "ngv_hex_s1.cfg"
if [ -f "restart_ngv_hex_s1.dat" ]; then run_case "ngv_hex_jst8k.cfg"; fi
if [ -f "restart_ngv_hex_jst8k.dat" ]; then run_case "ngv_hex_jst12k.cfg"; fi

# Part D: Coupled 6-layer tip-gap turbine rotor (SST+JST)
python3 couple_ngv_to_rotor_hex.py || echo "[WARN] couple_ngv_to_rotor_hex.py failed"
if [ -f "rot_coupled_s1.cfg" ]; then run_case "rot_coupled_s1.cfg"; fi
if [ -f "restart_rot_coupled_s1.dat" ]; then run_case "rot_coupled_jst12k.cfg"; fi
if [ -f "restart_rot_coupled_jst16k.cfg" ]; then run_case "rot_coupled_jst16k.cfg"; fi

touch .done
echo "=== Step 2 Final 3D Stage Closure COMPLETE ==="
"""
    sh_path = out_dir / "run_remote.sh"
    sh_path.write_text(run_sh)
    sh_path.chmod(sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Prepared 9 base SU2 configs + 2 couplers + 4 hex/prism meshes + run_remote.sh in {out_dir}")


if __name__ == "__main__":
    main()
