"""SU2 periodic-sector turbomachinery CFD adapter (case writer & ComponentMaps feedback parser)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from adapters.base import SolverAdapter, SolverJobManifest
from kj66.schemas import ComponentMaps, CycleResult, EngineSpec, FlowpathGeometry, SpeedLine, StationID


class SU2TurbomachineryAdapter(SolverAdapter):
    """Writes SU2 RANS periodic-sector CFD configs and parses speed-line maps back to cycle/."""

    solver_name = "SU2"

    def prepare_case(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        mesh_path: str | Path,
        out_dir: str | Path,
        turbine_mesh_path: str | Path | None = None,
    ) -> SolverJobManifest:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        comp_mesh_str = str(Path(mesh_path).name)
        turb_mesh_str = str(Path(turbine_mesh_path).name) if turbine_mesh_path else comp_mesh_str

        st2 = cycle.stations[int(StationID.COMP_INLET)]
        st3 = cycle.stations[int(StationID.COMP_EXIT)]
        st4 = cycle.stations[int(StationID.TURB_INLET)]
        st5 = cycle.stations[int(StationID.TURB_EXIT)]

        omega_rad_s = spec.design_omega_rad_s

        # Fix #3: Impeller-tip static pressure Ps2 (before vaned diffuser static recovery)
        g_comp = st3.gamma
        m2_abs = geom.compressor.m2_abs
        ps2_imp_pa = st3.pt_pa / ((1.0 + 0.5 * (g_comp - 1.0) * (m2_abs**2)) ** (g_comp / (g_comp - 1.0)))
        comp_sector_deg = 360.0 / geom.compressor.z_main

        comp_cfg = out / "su2_compressor_sector.cfg"
        comp_cfg.write_text(
            "\n".join(
                [
                    "% SU2 v8.1 Periodic Sector Compressor RANS Configuration (KJ-66)",
                    "SOLVER = RANS",
                    "KIND_TURB_MODEL = SST",
                    "MATH_PROBLEM = DIRECT",
                    f"MESH_FILENAME = {comp_mesh_str}",
                    "MESH_FORMAT = SU2",
                    "GRID_MOVEMENT = ROTATING_FRAME",
                    "MOTION_ORIGIN = 0.0 0.0 0.0",
                    f"ROTATION_RATE = 0.0 0.0 {omega_rad_s:.3f}",
                    "MACH_NUMBER = 0.35",
                    "REYNOLDS_NUMBER = 1.5e5",
                    "REYNOLDS_LENGTH = 0.066",
                    f"FREESTREAM_PRESSURE = {st2.ps_pa:.2f}",
                    f"FREESTREAM_TEMPERATURE = {st2.ts_k:.2f}",
                    f"MARKER_INLET = ( INLET, {st2.tt_k:.2f}, {st2.pt_pa:.2f}, 0.0, 0.0, 1.0 )",
                    f"MARKER_OUTLET = ( OUTLET, {ps2_imp_pa:.2f} )",
                    f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {comp_sector_deg:.6f}, 0.0, 0.0, 0.0 )",
                    "MARKER_EULER = ( SHROUD )",
                    "MARKER_HEATFLUX = ( WALL, 0.0 )",
                    "MARKER_ANALYZE = ( INLET, OUTLET )",
                    "MARKER_ANALYZE_AVERAGE = MASSFLUX",
                    "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",
                    "ITER = 2000",
                    "CFL_NUMBER = 0.25",
                    "CFL_ADAPT = NO",
                    "CFL_REDUCTION_TURB = 0.25",
                    "TIME_DISCRE_FLOW = EULER_IMPLICIT",
                    "CONV_NUM_METHOD_FLOW = ROE",
                    "MUSCL_FLOW = NO",
                    "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
                    "LINEAR_SOLVER = FGMRES",
                    "LINEAR_SOLVER_PREC = ILU",
                    "LINEAR_SOLVER_ITER = 10",
                    "CONV_RESIDUAL_MINVAL = -6",
                    "OUTPUT_WRT_FREQ = 500",
                    "OUTPUT_FILES = ( RESTART, PARAVIEW_MULTIBLOCK, SURFACE_PARAVIEW, SURFACE_CSV )",
                    "VOLUME_FILENAME = flow_compressor",
                    "SURFACE_FILENAME = surface_compressor",
                    "RESTART_FILENAME = restart_compressor.dat",
                    "CONV_FILENAME = history_compressor",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Fix #2: Turbine rotor inlet absolute flow vector matching NGV exit swirl alpha4_deg
        turb_sector_deg = 360.0 / geom.turbine.z_rotor
        alpha4_rad = math.radians(geom.turbine.alpha4_deg)
        theta_mid_rad = math.radians(0.5 * turb_sector_deg)
        u_z = math.cos(alpha4_rad)
        u_theta = math.sin(alpha4_rad)
        u_x = -u_theta * math.sin(theta_mid_rad)
        u_y = u_theta * math.cos(theta_mid_rad)

        turb_cfg = out / "su2_turbine_sector.cfg"
        turb_cfg.write_text(
            "\n".join(
                [
                    "% SU2 v8.1 Periodic Sector Axial Turbine RANS Configuration (KJ-66)",
                    "SOLVER = RANS",
                    "KIND_TURB_MODEL = SST",
                    "MATH_PROBLEM = DIRECT",
                    f"MESH_FILENAME = {turb_mesh_str}",
                    "MESH_FORMAT = SU2",
                    "GRID_MOVEMENT = ROTATING_FRAME",
                    "MOTION_ORIGIN = 0.0 0.0 0.0",
                    f"ROTATION_RATE = 0.0 0.0 {omega_rad_s:.3f}",
                    "MACH_NUMBER = 0.45",
                    "REYNOLDS_NUMBER = 4.0e4",
                    "REYNOLDS_LENGTH = 0.0065",
                    f"GAMMA_VALUE = {st4.gamma:.4f}",
                    f"GAS_CONSTANT = {st4.cp_j_per_kg_k * (st4.gamma - 1.0) / st4.gamma:.3f}",
                    f"FREESTREAM_PRESSURE = {st4.ps_pa:.2f}",
                    f"FREESTREAM_TEMPERATURE = {st4.ts_k:.2f}",
                    f"MARKER_INLET = ( INLET, {st4.tt_k:.2f}, {st4.pt_pa:.2f}, {u_x:.5f}, {u_y:.5f}, {u_z:.5f} )",
                    f"MARKER_OUTLET = ( OUTLET, {st5.ps_pa:.2f} )",
                    f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {turb_sector_deg:.6f}, 0.0, 0.0, 0.0 )",
                    "MARKER_SHROUD = ( SHROUD )",
                    "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",
                    "MARKER_ANALYZE = ( INLET, OUTLET )",
                    "MARKER_ANALYZE_AVERAGE = MASSFLUX",
                    "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",
                    "ITER = 2000",
                    "CFL_NUMBER = 0.30",
                    "CFL_ADAPT = NO",
                    "CFL_REDUCTION_TURB = 0.25",
                    "TIME_DISCRE_FLOW = EULER_IMPLICIT",
                    "CONV_NUM_METHOD_FLOW = ROE",
                    "MUSCL_FLOW = NO",
                    "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
                    "LINEAR_SOLVER = FGMRES",
                    "LINEAR_SOLVER_PREC = ILU",
                    "LINEAR_SOLVER_ITER = 10",
                    "CONV_RESIDUAL_MINVAL = -6",
                    "OUTPUT_WRT_FREQ = 500",
                    "OUTPUT_FILES = ( RESTART, PARAVIEW_MULTIBLOCK, SURFACE_PARAVIEW, SURFACE_CSV )",
                    "VOLUME_FILENAME = flow_turbine",
                    "SURFACE_FILENAME = surface_turbine",
                    "RESTART_FILENAME = restart_turbine.dat",
                    "CONV_FILENAME = history_turbine",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Fix #6: Post-processor extracting MARKER_ANALYZE averages into su2_speedlines.csv
        extract_py = out / "extract_speedlines.py"
        extract_py.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env python3",
                    '"""Parse SU2 MARKER_ANALYZE output logs into canonical su2_speedlines.csv."""',
                    "import csv, re",
                    "from pathlib import Path",
                    "",
                    "def parse_marker_block(text: str, marker: str) -> dict[str, float]:",
                    "    out = {}",
                    "    # Match SU2 v8.1 MARKER_ANALYZE summary lines if present",
                    "    for key, pat in [",
                    '        ("mdot", rf"Mass flow.*?{marker}.*?:\\s*([-+0-9.eE]+)"),',
                    '        ("pt", rf"Total pressure.*?{marker}.*?:\\s*([-+0-9.eE]+)"),',
                    '        ("tt", rf"Total temperature.*?{marker}.*?:\\s*([-+0-9.eE]+)"),',
                    "    ]:",
                    "        m = re.findall(pat, text, flags=re.IGNORECASE)",
                    "        if m:",
                    "            out[key] = abs(float(m[-1]))",
                    "    return out",
                    "",
                    "rows = []",
                    "for comp, log_name, n_sec, gamma in [",
                    f'    ("compressor", "compressor.log", {geom.compressor.z_main}, {st3.gamma:.4f}),',
                    f'    ("turbine", "turbine.log", {geom.turbine.z_rotor}, {st4.gamma:.4f}),',
                    "]:",
                    "    p = Path(log_name)",
                    "    if not p.exists():",
                    "        continue",
                    '    txt = p.read_text(encoding="utf-8", errors="ignore")',
                    '    inlet = parse_marker_block(txt, "INLET")',
                    '    outlet = parse_marker_block(txt, "OUTLET")',
                    '    if {"pt", "tt", "mdot"} <= inlet.keys() and {"pt", "tt"} <= outlet.keys():',
                    '        pt_in, tt_in = inlet["pt"], inlet["tt"]',
                    '        pt_out, tt_out = outlet["pt"], outlet["tt"]',
                    '        mdot_full = inlet["mdot"] * n_sec',
                    '        if comp == "compressor":',
                    "            pr = pt_out / pt_in",
                    "            eta = (pr ** ((gamma - 1.0) / gamma) - 1.0) / max(1e-6, (tt_out / tt_in) - 1.0)",
                    "        else:",
                    "            pr = pt_in / pt_out",
                    "            eta = (1.0 - tt_out / tt_in) / max(1e-6, 1.0 - (1.0 / pr) ** ((gamma - 1.0) / gamma))",
                    "        rows.append({",
                    '            "component": comp,',
                    f'            "rpm": {spec.design_rpm:.1f},',
                    '            "nc_frac": 1.0,',
                    '            "mdot_corr_kg_s": f"{mdot_full:.6f}",',
                    '            "pr": f"{pr:.5f}",',
                    '            "eta_is": f"{eta:.5f}",',
                    "        })",
                    "",
                    'with Path("su2_speedlines.csv").open("w", newline="", encoding="utf-8") as fh:',
                    '    w = csv.DictWriter(fh, fieldnames=["component", "rpm", "nc_frac", "mdot_corr_kg_s", "pr", "eta_is"])',
                    "    w.writeheader()",
                    "    w.writerows(rows)",
                    'print(f"Wrote {len(rows)} component points to su2_speedlines.csv")',
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        run_sh = out / "run_remote.sh"
        run_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "# Run compressor and turbine RANS sectors concurrently (proven non-MPI SU2 v8.1 binary)",
                    "SU2_CFD su2_compressor_sector.cfg > compressor.log 2>&1 &",
                    "PID_COMP=$!",
                    "SU2_CFD su2_turbine_sector.cfg > turbine.log 2>&1 &",
                    "PID_TURB=$!",
                    "RC_COMP=0; wait $PID_COMP || RC_COMP=$?",
                    "RC_TURB=0; wait $PID_TURB || RC_TURB=$?",
                    'echo "=== Compressor tail ==="; tail -n 25 compressor.log || true',
                    'echo "=== Turbine tail ==="; tail -n 25 turbine.log || true',
                    "python3 extract_speedlines.py || true",
                    "if [[ $RC_COMP -ne 0 || $RC_TURB -ne 0 ]]; then exit 1; fi",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="SU2",
            case_name=f"{spec.engine_name}_su2_turbomachinery",
            docker_image="ghcr.io/su2code/su2:v8.1.0-mpi",
            remote_command="bash run_remote.sh",
            mesh_file=str(mesh_path),
            config_files=[str(comp_cfg), str(turb_cfg), str(extract_py), str(run_sh)],
            expected_outputs=[
                "history_compressor.csv",
                "history_turbine.csv",
                "su2_speedlines.csv",
                "flow_compressor.vtm",
                "flow_turbine.vtm",
            ],
            boundary_summary={
                "pt2_pa": st2.pt_pa,
                "tt2_k": st2.tt_k,
                "ps2_imp_pa": ps2_imp_pa,
                "pt4_pa": st4.pt_pa,
                "tt4_k": st4.tt_k,
                "alpha4_deg": geom.turbine.alpha4_deg,
                "ps5_pa": st5.ps_pa,
                "design_rpm": spec.design_rpm,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def prepare_ngv_rotor_stage(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        ngv_mesh_path: str | Path,
        rotor_mesh_path: str | Path,
        out_dir: str | Path,
    ) -> SolverJobManifest:
        """Prepare Run 2c: 1-way coupled 3D ParaBlade NGV -> 3D ParaBlade Rotor stage at 117,000 RPM."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ngv_mesh = Path(ngv_mesh_path).name
        rotor_mesh = Path(rotor_mesh_path).name

        st4 = cycle.stations[int(StationID.TURB_INLET)]
        st5 = cycle.stations[int(StationID.TURB_EXIT)]
        r_gas = st4.cp_j_per_kg_k * (st4.gamma - 1.0) / st4.gamma
        omega = spec.design_omega_rad_s
        ngv_sector_deg = 360.0 / geom.turbine.z_ngv
        rot_sector_deg = 360.0 / geom.turbine.z_rotor
        ps_inter = 144000.0  # Inter-stage static pressure matching M4_abs ~= 0.75-0.78 (R ~= 0.315)

        ngv_base = [
            "% SU2 v8.1 Run 2c Stationary 15-Vane ParaBlade NGV (24 deg conformal periodic)",
            "SOLVER = RANS",
            "KIND_TURB_MODEL = SST",
            "MATH_PROBLEM = DIRECT",
            f"MESH_FILENAME = {ngv_mesh}",
            "MESH_FORMAT = SU2",
            "GRID_MOVEMENT = NONE",
            f"GAMMA_VALUE = {st4.gamma:.4f}",
            f"GAS_CONSTANT = {r_gas:.3f}",
            "MACH_NUMBER = 0.50",
            "REYNOLDS_NUMBER = 6.0e4",
            "REYNOLDS_LENGTH = 0.010",
            f"FREESTREAM_PRESSURE = {ps_inter:.2f}",
            f"FREESTREAM_TEMPERATURE = {st4.tt_k:.2f}",
            f"MARKER_INLET = ( INLET, {st4.tt_k:.2f}, {st4.pt_pa:.2f}, 0.0, 0.0, 1.0 )",
            f"MARKER_OUTLET = ( OUTLET, {ps_inter:.2f} )",
            f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {ngv_sector_deg:.6f}, 0.0, 0.0, 0.0 )",
            "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",
            "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",
            "TIME_DISCRE_FLOW = EULER_IMPLICIT",
            "CONV_NUM_METHOD_FLOW = ROE",
            "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
            "LINEAR_SOLVER = FGMRES",
            "LINEAR_SOLVER_PREC = ILU",
            "LINEAR_SOLVER_ITER = 10",
            "CFL_ADAPT = NO",
            "CFL_REDUCTION_TURB = 0.25",
            "CONV_RESIDUAL_MINVAL = -10",
            "OUTPUT_WRT_FREQ = 1000",
            "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",
            "VOLUME_FILENAME = flow_ngv_stage",
            "SURFACE_FILENAME = surface_ngv_stage",
            "RESTART_FILENAME = restart_ngv_stage.dat",
            "SOLUTION_FILENAME = restart_ngv_stage.dat",
            "CONV_FILENAME = history_ngv_stage",
        ]
        ngv_s1 = out / "ngv_stage_s1.cfg"
        ngv_s1.write_text("\n".join([*ngv_base, "RESTART_SOL = NO", "MUSCL_FLOW = NO", "CFL_NUMBER = 0.35", "ITER = 2500"]) + "\n", encoding="utf-8")
        ngv_s2 = out / "ngv_stage_s2.cfg"
        ngv_s2.write_text("\n".join([*ngv_base, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.25", "ITER = 1500"]) + "\n", encoding="utf-8")

        # Rotor config generator + NGV->Rotor coupling script executed on VM after NGV converges
        couple_py = out / "couple_ngv_to_rotor.py"
        couple_py.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env python3",
                    '"""Extract 3D NGV exit swirl/Pt/Tt and generate coupled 117k RPM ParaBlade rotor configs."""',
                    "import csv, json, math",
                    "from pathlib import Path",
                    "",
                    f"GAMMA = {st4.gamma:.4f}",
                    f"R_GAS = {r_gas:.3f}",
                    "CP = GAMMA * R_GAS / (GAMMA - 1.0)",
                    f"OMEGA = {omega:.3f}",
                    f"ROT_MESH = '{rotor_mesh}'",
                    f"NGV_MESH = '{ngv_mesh}'",
                    f"ROT_SEC_DEG = {rot_sector_deg:.6f}",
                    f"N_NGV = {geom.turbine.z_ngv}",
                    f"N_ROT = {geom.turbine.z_rotor}",
                    f"PS5_PA = {st5.ps_pa:.2f}",
                    "",
                    "def integrate_surface(csv_p, su2_p, n_sec):",
                    "    lines = Path(su2_p).read_text().splitlines()",
                    '    tris = {"INLET": [], "OUTLET": []}; coords = []; i = 0',
                    "    while i < len(lines):",
                    "        s = lines[i].strip()",
                    '        if s.startswith("NPOIN="):',
                    '            n = int(s.split("=")[1])',
                    "            for j in range(1, n + 1):",
                    "                p = lines[i + j].split(); coords.append((float(p[0]), float(p[1]), float(p[2])))",
                    "            i += n",
                    '        elif s.startswith("MARKER_TAG="):',
                    '            tag = s.split("=")[1].strip(); ne = int(lines[i+1].split("=")[1].strip())',
                    "            if tag in tris:",
                    "                for k in range(ne): tris[tag].append([int(x) for x in lines[i+2+k].split()[1:4]])",
                    "            i += ne + 1",
                    "        i += 1",
                    "    nodes = {}",
                    "    with Path(csv_p).open() as fh:",
                    "        for r in csv.DictReader(fh):",
                    '            nodes[int(r["PointID"])] = (float(r["Pressure"]), float(r["Temperature"]), float(r["Density"]), float(r["Velocity_x"]), float(r["Velocity_y"]), float(r["Velocity_z"]))',
                    "    res = {}",
                    '    for m in ("INLET", "OUTLET"):',
                    "        md = ptn = ttn = psn = vzn = vthn = area = 0.0",
                    "        for p0, p1, p2 in tris[m]:",
                    "            if not (p0 in nodes and p1 in nodes and p2 in nodes): continue",
                    "            x0,y0,z0 = coords[p0]; x1,y1,z1 = coords[p1]; x2,y2,z2 = coords[p2]",
                    "            ax,ay,az = x1-x0,y1-y0,z1-z0; bx,by,bz = x2-x0,y2-y0,z2-z0",
                    "            nx,ny,nz = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx",
                    "            da = 0.5*math.sqrt(nx*nx+ny*ny+nz*nz)",
                    "            if da <= 0: continue",
                    "            nx/=2*da; ny/=2*da; nz/=2*da",
                    "            xc, yc = (x0+x1+x2)/3.0, (y0+y1+y2)/3.0; rc = max(1e-9, math.hypot(xc, yc))",
                    "            vals = [nodes[p0], nodes[p1], nodes[p2]]",
                    "            p = sum(v[0] for v in vals)/3; t = sum(v[1] for v in vals)/3; rho = sum(v[2] for v in vals)/3",
                    "            vx = sum(v[3] for v in vals)/3; vy = sum(v[4] for v in vals)/3; vz = sum(v[5] for v in vals)/3",
                    "            vth = (-yc*vx + xc*vy) / rc",
                    "            vmag = math.sqrt(vx*vx+vy*vy+vz*vz)",
                    "            tt = t + 0.5*vmag*vmag/CP",
                    "            pt_loc = p * ((tt/max(1.0,t))**(GAMMA/(GAMMA-1.0)))",
                    "            dm = rho * abs(vx*nx+vy*ny+vz*nz) * da",
                    "            md += dm; area += da; w = dm if dm > 0 else da",
                    "            ptn += pt_loc*w; ttn += tt*w; psn += p*w; vzn += vz*w; vthn += vth*w",
                    "        wt = md if md > 0 else max(1e-12, area)",
                    "        vz_a, vth_a = vzn/wt, vthn/wt",
                    '        res[m] = {"mdot_360": md*n_sec, "pt": ptn/wt, "tt": ttn/wt, "ps": psn/wt, "vz": vz_a, "vth": vth_a, "alpha_deg": math.degrees(math.atan2(vth_a, max(1e-6, vz_a)))}',
                    "    return res",
                    "",
                    'ngv_res = integrate_surface("surface_ngv_stage.csv", NGV_MESH, N_NGV)',
                    'pt_inter = ngv_res["OUTLET"]["pt"]',
                    'tt_inter = ngv_res["OUTLET"]["tt"]',
                    'alpha_3d = abs(ngv_res["OUTLET"]["alpha_deg"])',
                    'print("NGV 3D Exit:", json.dumps(ngv_res, indent=2))',
                    "",
                    "def write_rotor_cfgs(tag, pt_in, tt_in, alpha_deg):",
                    "    ar = math.radians(alpha_deg); tm = math.radians(0.5 * ROT_SEC_DEG)",
                    "    uz = math.cos(ar); uth = math.sin(ar); ux = -uth*math.sin(tm); uy = uth*math.cos(tm)",
                    "    base = [",
                    '        f"% SU2 v8.1 Run 2c Rotor {tag} (alpha={alpha_deg:.2f} deg)" ,',
                    '        "SOLVER = RANS", "KIND_TURB_MODEL = SST", "MATH_PROBLEM = DIRECT",',
                    '        f"MESH_FILENAME = {ROT_MESH}", "MESH_FORMAT = SU2",',
                    '        "GRID_MOVEMENT = ROTATING_FRAME", "MOTION_ORIGIN = 0.0 0.0 0.0",',
                    '        f"ROTATION_RATE = 0.0 0.0 {OMEGA:.3f}",',
                    '        f"GAMMA_VALUE = {GAMMA:.4f}", f"GAS_CONSTANT = {R_GAS:.3f}",',
                    '        "MACH_NUMBER = 0.65", "REYNOLDS_NUMBER = 5.0e4", "REYNOLDS_LENGTH = 0.0065",',
                    '        f"FREESTREAM_PRESSURE = {PS5_PA:.2f}", f"FREESTREAM_TEMPERATURE = {tt_in:.2f}",',
                    '        f"MARKER_INLET = ( INLET, {tt_in:.2f}, {pt_in:.2f}, {ux:.5f}, {uy:.5f}, {uz:.5f} )",',
                    '        f"MARKER_OUTLET = ( OUTLET, {PS5_PA:.2f} )",',
                    '        f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {ROT_SEC_DEG:.6f}, 0.0, 0.0, 0.0 )",',
                    '        "MARKER_SHROUD = ( SHROUD )", "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",',
                    '        "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",',
                    '        "TIME_DISCRE_FLOW = EULER_IMPLICIT", "CONV_NUM_METHOD_FLOW = ROE", "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",',
                    '        "LINEAR_SOLVER = FGMRES", "LINEAR_SOLVER_PREC = ILU", "LINEAR_SOLVER_ITER = 10",',
                    '        "CFL_ADAPT = NO", "CFL_REDUCTION_TURB = 0.25", "CONV_RESIDUAL_MINVAL = -10",',
                    '        "OUTPUT_WRT_FREQ = 1000", "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",',
                    '        f"VOLUME_FILENAME = flow_{tag}", f"SURFACE_FILENAME = surface_{tag}",',
                    '        f"RESTART_FILENAME = restart_{tag}.dat", f"SOLUTION_FILENAME = restart_{tag}.dat", f"CONV_FILENAME = history_{tag}",',
                    "    ]",
                    '    Path(f"{tag}_s1.cfg").write_text("\\n".join([*base, "RESTART_SOL = NO", "MUSCL_FLOW = NO", "CFL_NUMBER = 0.20", "ITER = 3000"]) + "\\n")',
                    '    Path(f"{tag}_s2.cfg").write_text("\\n".join([*base, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.12", "ITER = 1500"]) + "\\n")',
                    "",
                    'write_rotor_cfgs("rotor_ngv_coupled_117k", pt_inter, tt_inter, alpha_3d)',
                    'write_rotor_cfgs("rotor_design_62deg_117k", 201200.0, tt_inter, 62.0)',
                    'Path("ngv_3d_summary.json").write_text(json.dumps({"ngv": ngv_res, "coupled_alpha_deg": alpha_3d}, indent=2) + "\\n")',
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        run_sh = out / "run_remote.sh"
        run_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "NPROCS_RAW=${NPROCS:-32}",
                    "MPI_RANKS=$(( NPROCS_RAW > 32 ? 32 : NPROCS_RAW ))",
                    'echo "=== Run 2c Step 1: Stationary 15-Vane ParaBlade NGV (${MPI_RANKS} MPI ranks) ==="',
                    'mpirun -np "${MPI_RANKS}" SU2_CFD ngv_stage_s1.cfg > ngv_stage_s1.log 2>&1 || echo "[WARN] ngv s1 non-zero"',
                    'if [[ -f restart_ngv_stage.dat ]]; then mpirun -np "${MPI_RANKS}" SU2_CFD ngv_stage_s2.cfg > ngv_stage_s2.log 2>&1 || echo "[WARN] ngv s2 failed"; fi',
                    "python3 couple_ngv_to_rotor.py",
                    "for TAG in rotor_ngv_coupled_117k rotor_design_62deg_117k; do",
                    '  echo "=== Run 2c Step 2: ${TAG} (${MPI_RANKS} MPI ranks) ==="',
                    '  mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s1.cfg" > "${TAG}_s1.log" 2>&1 || echo "[WARN] ${TAG} s1 non-zero"',
                    '  if [[ -f "restart_${TAG}.dat" ]]; then mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s2.cfg" > "${TAG}_s2.log" 2>&1 || echo "[WARN] ${TAG} s2 failed"; fi',
                    "done",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="SU2",
            case_name=f"{spec.engine_name}_su2_run2c_ngv_rotor",
            docker_image="kj66-su2:ubuntu2004-mpich",
            remote_command="bash run_remote.sh",
            mesh_file=str(ngv_mesh_path),
            config_files=[str(ngv_s1), str(ngv_s2), str(couple_py), str(run_sh)],
            expected_outputs=["ngv_3d_summary.json", "surface_ngv_stage.csv", "surface_rotor_ngv_coupled_117k.csv", "surface_rotor_68deg_117k.csv"],
            boundary_summary={
                "pt4_pa": st4.pt_pa,
                "tt4_k": st4.tt_k,
                "ps_inter_pa": ps_inter,
                "ps5_pa": st5.ps_pa,
                "design_rpm": spec.design_rpm,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def prepare_speedline_sweep(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        comp_mesh_path: str | Path,
        turb_mesh_path: str | Path,
        out_dir: str | Path,
        rpms: tuple[float, ...] = (117000.0, 95000.0),
    ) -> SolverJobManifest:
        """Generate a resumable 2-stage warm-start (1st-order -> 2nd-order MUSCL) dual-RPM SU2 sweep."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        comp_mesh = Path(comp_mesh_path).name
        turb_mesh = Path(turb_mesh_path).name

        st2 = cycle.stations[int(StationID.COMP_INLET)]
        st3 = cycle.stations[int(StationID.COMP_EXIT)]
        st4 = cycle.stations[int(StationID.TURB_INLET)]
        st5 = cycle.stations[int(StationID.TURB_EXIT)]

        comp_sector_deg = 360.0 / geom.compressor.z_main
        turb_sector_deg = 360.0 / geom.turbine.z_rotor
        alpha4_rad = math.radians(geom.turbine.alpha4_deg)
        theta_mid_rad = math.radians(0.5 * turb_sector_deg)
        u_z = math.cos(alpha4_rad)
        u_theta = math.sin(alpha4_rad)
        u_x = -u_theta * math.sin(theta_mid_rad)
        u_y = u_theta * math.cos(theta_mid_rad)
        r_gas_turb = st4.cp_j_per_kg_k * (st4.gamma - 1.0) / st4.gamma

        points: list[dict[str, object]] = []
        for rpm in rpms:
            nc = rpm / spec.design_rpm
            omega = rpm * 2.0 * math.pi / 60.0
            if nc >= 0.95:
                comp_ps = [125000.0, 141000.0, 155000.0]
                turb_ps = [105000.0, 114300.0, 125000.0]
                pt4_pt = st4.pt_pa
                tt4_pt = st4.tt_k
            else:
                comp_ps = [118000.0, 128000.0]
                turb_ps = [108000.0, 116000.0]
                pt4_pt = st2.pt_pa * (1.0 + (spec.opr - 1.0) * (nc**2)) * (1.0 - spec.components.dp_comb_frac)
                tt4_pt = max(820.0, st4.tt_k * (0.85 + 0.15 * nc))

            for ps in comp_ps:
                tag = f"comp_{int(rpm//1000)}k_ps{int(ps//1000)}"
                points.append({
                    "tag": tag, "component": "compressor", "rpm": rpm, "nc": nc,
                    "omega": omega, "mesh": comp_mesh, "n_sec": geom.compressor.z_main,
                    "gamma": st3.gamma, "r_gas": 287.05, "ps_out": ps,
                    "pt_in": st2.pt_pa, "tt_in": st2.tt_k, "dir": (0.0, 0.0, 1.0),
                    "sector_deg": comp_sector_deg, "shroud_euler": True,
                })
            for ps in turb_ps:
                tag = f"turb_{int(rpm//1000)}k_ps{int(ps//1000)}"
                points.append({
                    "tag": tag, "component": "turbine", "rpm": rpm, "nc": nc,
                    "omega": omega, "mesh": turb_mesh, "n_sec": geom.turbine.z_rotor,
                    "gamma": st4.gamma, "r_gas": r_gas_turb, "ps_out": ps,
                    "pt_in": pt4_pt, "tt_in": tt4_pt, "dir": (u_x, u_y, u_z),
                    "sector_deg": turb_sector_deg, "shroud_euler": False,
                })

        cfg_files: list[str] = []
        for pt in points:
            tag = str(pt["tag"])
            ux, uy, uz = pt["dir"]  # type: ignore[misc]
            shroud_lines = (
                ["MARKER_EULER = ( SHROUD )", "MARKER_HEATFLUX = ( WALL, 0.0 )"]
                if pt["shroud_euler"]
                else ["MARKER_SHROUD = ( SHROUD )", "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )"]
            )
            base_lines = [
                f"% SU2 v8.1 Run 2b Point: {tag}",
                "SOLVER = RANS",
                "KIND_TURB_MODEL = SST",
                "MATH_PROBLEM = DIRECT",
                f"MESH_FILENAME = {pt['mesh']}",
                "MESH_FORMAT = SU2",
                "GRID_MOVEMENT = ROTATING_FRAME",
                "MOTION_ORIGIN = 0.0 0.0 0.0",
                f"ROTATION_RATE = 0.0 0.0 {float(pt['omega']):.3f}",
                f"GAMMA_VALUE = {float(pt['gamma']):.4f}",
                f"GAS_CONSTANT = {float(pt['r_gas']):.3f}",
                "MACH_NUMBER = 0.40",
                "REYNOLDS_NUMBER = 1.5e5",
                "REYNOLDS_LENGTH = 0.033",
                f"FREESTREAM_PRESSURE = {float(pt['ps_out']):.2f}",
                f"FREESTREAM_TEMPERATURE = {float(pt['tt_in']):.2f}",
                f"MARKER_INLET = ( INLET, {float(pt['tt_in']):.2f}, {float(pt['pt_in']):.2f}, {ux:.5f}, {uy:.5f}, {uz:.5f} )",
                f"MARKER_OUTLET = ( OUTLET, {float(pt['ps_out']):.2f} )",
                f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {float(pt['sector_deg']):.6f}, 0.0, 0.0, 0.0 )",
                *shroud_lines,
                "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",
                "TIME_DISCRE_FLOW = EULER_IMPLICIT",
                "CONV_NUM_METHOD_FLOW = ROE",
                "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
                "LINEAR_SOLVER = FGMRES",
                "LINEAR_SOLVER_PREC = ILU",
                "LINEAR_SOLVER_ITER = 10",
                "CFL_ADAPT = NO",
                "CFL_REDUCTION_TURB = 0.25",
                "CONV_RESIDUAL_MINVAL = -10",
                "OUTPUT_WRT_FREQ = 1000",
                "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",
                f"VOLUME_FILENAME = flow_{tag}",
                f"SURFACE_FILENAME = surface_{tag}",
                f"RESTART_FILENAME = restart_{tag}.dat",
                f"SOLUTION_FILENAME = restart_{tag}.dat",
                f"CONV_FILENAME = history_{tag}",
            ]
            # Stage A: 1st-order cold start (safer CFL=0.20 for turbine, 0.30 for compressor)
            cfl_s1 = 0.30 if pt["component"] == "compressor" else 0.20
            cfg_s1 = out / f"{tag}_s1.cfg"
            cfg_s1.write_text("\n".join([*base_lines, "RESTART_SOL = NO", "MUSCL_FLOW = NO", f"CFL_NUMBER = {cfl_s1:.2f}", "ITER = 3500"]) + "\n", encoding="utf-8")
            # Stage B: 2nd-order MUSCL warm-start polish (1500 iters)
            cfg_s2 = out / f"{tag}_s2.cfg"
            cfg_s2.write_text("\n".join([*base_lines, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.18", "ITER = 1500"]) + "\n", encoding="utf-8")
            cfg_files.extend([str(cfg_s1), str(cfg_s2)])

        # Triangle-integrated mass-flow-weighted post-processor
        meta_json = out / "sweep_points.json"
        import json as _json
        meta_json.write_text(_json.dumps(points, indent=2) + "\n", encoding="utf-8")

        extract_py = out / "extract_speedlines.py"
        extract_py.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env python3",
                    '"""Triangle-integrated mass-flow-weighted SU2 speed-line extractor (Run 2b)."""',
                    "import csv, json, math",
                    "from pathlib import Path",
                    "",
                    "def load_mesh(su2_path):",
                    "    lines = Path(su2_path).read_text().splitlines()",
                    '    tris = {"INLET": [], "OUTLET": []}',
                    "    coords = []",
                    "    i = 0",
                    "    while i < len(lines):",
                    "        s = lines[i].strip()",
                    '        if s.startswith("NPOIN="):',
                    '            n = int(s.split("=")[1])',
                    "            for j in range(1, n + 1):",
                    "                p = lines[i + j].split()",
                    "                coords.append((float(p[0]), float(p[1]), float(p[2])))",
                    "            i += n",
                    '        elif s.startswith("MARKER_TAG="):',
                    '            tag = s.split("=")[1].strip()',
                    '            ne = int(lines[i + 1].split("=")[1].strip())',
                    "            if tag in tris:",
                    "                for k in range(ne):",
                    "                    tris[tag].append([int(x) for x in lines[i + 2 + k].split()[1:4]])",
                    "            i += ne + 1",
                    "        i += 1",
                    "    return coords, tris",
                    "",
                    'points = json.loads(Path("sweep_points.json").read_text())',
                    "mesh_cache = {}",
                    "rows = []",
                    "for pt in points:",
                    '    csv_p = Path(f"surface_{pt[\'tag\']}.csv")',
                    "    if not csv_p.exists():",
                    "        continue",
                    '    mname = pt["mesh"]',
                    "    if mname not in mesh_cache:",
                    "        mesh_cache[mname] = load_mesh(mname)",
                    "    coords, tris = mesh_cache[mname]",
                    "    nodes = {}",
                    "    with csv_p.open() as fh:",
                    "        for r in csv.DictReader(fh):",
                    '            nodes[int(r["PointID"])] = (float(r["Pressure"]), float(r["Temperature"]), float(r["Density"]), float(r["Velocity_x"]), float(r["Velocity_y"]), float(r["Velocity_z"]))',
                    '    g, rg, nsec = float(pt["gamma"]), float(pt["r_gas"]), int(pt["n_sec"])',
                    "    cp = g * rg / (g - 1.0)",
                    "    res = {}",
                    '    for m in ("INLET", "OUTLET"):',
                    "        md = ptn = ttn = area = 0.0",
                    "        for p0, p1, p2 in tris[m]:",
                    "            if not (p0 in nodes and p1 in nodes and p2 in nodes): continue",
                    "            x0,y0,z0 = coords[p0]; x1,y1,z1 = coords[p1]; x2,y2,z2 = coords[p2]",
                    "            ax,ay,az = x1-x0,y1-y0,z1-z0; bx,by,bz = x2-x0,y2-y0,z2-z0",
                    "            nx,ny,nz = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx",
                    "            da = 0.5 * math.sqrt(nx*nx+ny*ny+nz*nz)",
                    "            if da <= 0: continue",
                    "            nx/=2*da; ny/=2*da; nz/=2*da",
                    "            vals = [nodes[p0], nodes[p1], nodes[p2]]",
                    "            p = sum(v[0] for v in vals)/3; t = sum(v[1] for v in vals)/3; rho = sum(v[2] for v in vals)/3",
                    "            vx = sum(v[3] for v in vals)/3; vy = sum(v[4] for v in vals)/3; vz = sum(v[5] for v in vals)/3",
                    "            vmag = math.sqrt(vx*vx+vy*vy+vz*vz)",
                    "            tt = t + 0.5*vmag*vmag/cp",
                    "            pt_loc = p * ((tt/max(1.0,t))**(g/(g-1.0)))",
                    "            dm = rho * abs(vx*nx+vy*ny+vz*nz) * da",
                    "            md += dm; area += da; w = dm if dm > 0 else da",
                    "            ptn += pt_loc * w; ttn += tt * w",
                    "        wt = md if md > 0 else max(1e-12, area)",
                    "        res[m] = (md * nsec, ptn / wt, ttn / wt)",
                    '    md_in, pt_in, tt_in = res["INLET"]',
                    '    md_out, pt_out, tt_out = res["OUTLET"]',
                    "    m_err = abs(md_in - md_out) / max(1e-9, 0.5 * (md_in + md_out))",
                    '    if pt["component"] == "compressor":',
                    "        pr = pt_out / max(1.0, pt_in)",
                    "        eta = (pr**((g-1.0)/g) - 1.0) / max(1e-6, (tt_out/tt_in) - 1.0)",
                    "    else:",
                    "        pr = pt_in / max(1.0, pt_out)",
                    "        eta = (1.0 - tt_out/tt_in) / max(1e-6, 1.0 - (1.0/max(1.01, pr))**((g-1.0)/g))",
                    "    rows.append({",
                    '        "tag": pt["tag"], "component": pt["component"], "rpm": f"{float(pt[\'rpm\']):.1f}",',
                    '        "nc_frac": f"{float(pt[\'nc\']):.4f}", "mdot_corr_kg_s": f"{0.5*(md_in+md_out):.6f}",',
                    '        "mass_rel_err": f"{m_err:.5f}", "pr": f"{pr:.5f}", "eta_is": f"{eta:.5f}",',
                    "    })",
                    'with Path("su2_speedlines.csv").open("w", newline="", encoding="utf-8") as fh:',
                    '    w = csv.DictWriter(fh, fieldnames=["tag","component","rpm","nc_frac","mdot_corr_kg_s","mass_rel_err","pr","eta_is"])',
                    "    w.writeheader(); w.writerows(rows)",
                    'print(f"Extracted {len(rows)} Run 2b speed-line points to su2_speedlines.csv")',
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        run_sh = out / "run_remote.sh"
        tags_str = " ".join(str(pt["tag"]) for pt in points)
        run_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "NPROCS_RAW=${NPROCS:-32}",
                    "MPI_RANKS=$(( NPROCS_RAW > 32 ? 32 : NPROCS_RAW ))",
                    f"POINTS=({tags_str})",
                    'for TAG in "${POINTS[@]}"; do',
                    '  if [[ -f "${TAG}.done" ]]; then echo "[SKIP] ${TAG}"; continue; fi',
                    '  echo "=== Running ${TAG} Stage 1 (1st-order cold start, ${MPI_RANKS} MPI ranks) ==="',
                    '  mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s1.cfg" > "${TAG}_s1.log" 2>&1 || echo "[WARN] ${TAG} s1 exited non-zero"',
                    '  if [[ -f "restart_${TAG}.dat" ]]; then',
                    '    echo "=== Running ${TAG} Stage 2 (2nd-order MUSCL warm start, ${MPI_RANKS} MPI ranks) ==="',
                    '    mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s2.cfg" > "${TAG}_s2.log" 2>&1 || echo "[WARN] ${TAG} s2 failed; keeping s1 surface CSV"',
                    '  fi',
                    '  touch "${TAG}.done"',
                    "done",
                    "python3 extract_speedlines.py",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="SU2",
            case_name=f"{spec.engine_name}_su2_run2b_sweep",
            docker_image="kj66-su2:ubuntu2004-mpich",
            remote_command="bash run_remote.sh",
            mesh_file=str(comp_mesh_path),
            config_files=[*cfg_files, str(meta_json), str(extract_py), str(run_sh)],
            expected_outputs=["su2_speedlines.csv"],
            boundary_summary={
                "n_points": float(len(points)),
                "rpms": ",".join(str(int(r)) for r in rpms),
                "comp_mesh": comp_mesh,
                "turb_mesh": turb_mesh,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def prepare_ngv_rotor_stage(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        ngv_mesh_path: str | Path,
        rotor_mesh_path: str | Path,
        out_dir: str | Path,
    ) -> SolverJobManifest:
        """Prepare Run 2c: 1-way coupled 3D ParaBlade NGV -> 3D ParaBlade Rotor stage at 117,000 RPM."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ngv_mesh = Path(ngv_mesh_path).name
        rotor_mesh = Path(rotor_mesh_path).name

        st4 = cycle.stations[int(StationID.TURB_INLET)]
        st5 = cycle.stations[int(StationID.TURB_EXIT)]
        r_gas = st4.cp_j_per_kg_k * (st4.gamma - 1.0) / st4.gamma
        omega = spec.design_omega_rad_s
        ngv_sector_deg = 360.0 / geom.turbine.z_ngv
        rot_sector_deg = 360.0 / geom.turbine.z_rotor
        ps_inter = 144000.0  # Inter-stage static pressure matching M4_abs ~= 0.75-0.78 (R ~= 0.315)

        ngv_base = [
            "% SU2 v8.1 Run 2c Stationary 15-Vane ParaBlade NGV (24 deg conformal periodic)",
            "SOLVER = RANS",
            "KIND_TURB_MODEL = SST",
            "MATH_PROBLEM = DIRECT",
            f"MESH_FILENAME = {ngv_mesh}",
            "MESH_FORMAT = SU2",
            "GRID_MOVEMENT = NONE",
            f"GAMMA_VALUE = {st4.gamma:.4f}",
            f"GAS_CONSTANT = {r_gas:.3f}",
            "MACH_NUMBER = 0.50",
            "REYNOLDS_NUMBER = 6.0e4",
            "REYNOLDS_LENGTH = 0.010",
            f"FREESTREAM_PRESSURE = {ps_inter:.2f}",
            f"FREESTREAM_TEMPERATURE = {st4.tt_k:.2f}",
            f"MARKER_INLET = ( INLET, {st4.tt_k:.2f}, {st4.pt_pa:.2f}, 0.0, 0.0, 1.0 )",
            f"MARKER_OUTLET = ( OUTLET, {ps_inter:.2f} )",
            f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {ngv_sector_deg:.6f}, 0.0, 0.0, 0.0 )",
            "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",
            "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",
            "TIME_DISCRE_FLOW = EULER_IMPLICIT",
            "CONV_NUM_METHOD_FLOW = ROE",
            "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
            "LINEAR_SOLVER = FGMRES",
            "LINEAR_SOLVER_PREC = ILU",
            "LINEAR_SOLVER_ITER = 10",
            "CFL_ADAPT = NO",
            "CFL_REDUCTION_TURB = 0.25",
            "CONV_RESIDUAL_MINVAL = -10",
            "OUTPUT_WRT_FREQ = 1000",
            "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",
            "VOLUME_FILENAME = flow_ngv_stage",
            "SURFACE_FILENAME = surface_ngv_stage",
            "RESTART_FILENAME = restart_ngv_stage.dat",
            "SOLUTION_FILENAME = restart_ngv_stage.dat",
            "CONV_FILENAME = history_ngv_stage",
        ]
        ngv_s1 = out / "ngv_stage_s1.cfg"
        ngv_s1.write_text("\n".join([*ngv_base, "RESTART_SOL = NO", "MUSCL_FLOW = NO", "CFL_NUMBER = 0.35", "ITER = 2500"]) + "\n", encoding="utf-8")
        ngv_s2 = out / "ngv_stage_s2.cfg"
        ngv_s2.write_text("\n".join([*ngv_base, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.25", "ITER = 1500"]) + "\n", encoding="utf-8")

        # Rotor config generator + NGV->Rotor coupling script executed on VM after NGV converges
        couple_py = out / "couple_ngv_to_rotor.py"
        couple_py.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env python3",
                    '"""Extract 3D NGV exit swirl/Pt/Tt and generate coupled 117k RPM ParaBlade rotor configs."""',
                    "import csv, json, math",
                    "from pathlib import Path",
                    "",
                    f"GAMMA = {st4.gamma:.4f}",
                    f"R_GAS = {r_gas:.3f}",
                    "CP = GAMMA * R_GAS / (GAMMA - 1.0)",
                    f"OMEGA = {omega:.3f}",
                    f"ROT_MESH = '{rotor_mesh}'",
                    f"NGV_MESH = '{ngv_mesh}'",
                    f"ROT_SEC_DEG = {rot_sector_deg:.6f}",
                    f"N_NGV = {geom.turbine.z_ngv}",
                    f"N_ROT = {geom.turbine.z_rotor}",
                    f"PS5_PA = {st5.ps_pa:.2f}",
                    "",
                    "def integrate_surface(csv_p, su2_p, n_sec):",
                    "    lines = Path(su2_p).read_text().splitlines()",
                    '    tris = {"INLET": [], "OUTLET": []}; coords = []; i = 0',
                    "    while i < len(lines):",
                    "        s = lines[i].strip()",
                    '        if s.startswith("NPOIN="):',
                    '            n = int(s.split("=")[1])',
                    "            for j in range(1, n + 1):",
                    "                p = lines[i + j].split(); coords.append((float(p[0]), float(p[1]), float(p[2])))",
                    "            i += n",
                    '        elif s.startswith("MARKER_TAG="):',
                    '            tag = s.split("=")[1].strip(); ne = int(lines[i+1].split("=")[1].strip())',
                    "            if tag in tris:",
                    "                for k in range(ne): tris[tag].append([int(x) for x in lines[i+2+k].split()[1:4]])",
                    "            i += ne + 1",
                    "        i += 1",
                    "    nodes = {}",
                    "    with Path(csv_p).open() as fh:",
                    "        for r in csv.DictReader(fh):",
                    '            nodes[int(r["PointID"])] = (float(r["Pressure"]), float(r["Temperature"]), float(r["Density"]), float(r["Velocity_x"]), float(r["Velocity_y"]), float(r["Velocity_z"]))',
                    "    res = {}",
                    '    for m in ("INLET", "OUTLET"):',
                    "        md = ptn = ttn = psn = vzn = vthn = area = 0.0",
                    "        for p0, p1, p2 in tris[m]:",
                    "            if not (p0 in nodes and p1 in nodes and p2 in nodes): continue",
                    "            x0,y0,z0 = coords[p0]; x1,y1,z1 = coords[p1]; x2,y2,z2 = coords[p2]",
                    "            ax,ay,az = x1-x0,y1-y0,z1-z0; bx,by,bz = x2-x0,y2-y0,z2-z0",
                    "            nx,ny,nz = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx",
                    "            da = 0.5*math.sqrt(nx*nx+ny*ny+nz*nz)",
                    "            if da <= 0: continue",
                    "            nx/=2*da; ny/=2*da; nz/=2*da",
                    "            xc, yc = (x0+x1+x2)/3.0, (y0+y1+y2)/3.0; rc = max(1e-9, math.hypot(xc, yc))",
                    "            vals = [nodes[p0], nodes[p1], nodes[p2]]",
                    "            p = sum(v[0] for v in vals)/3; t = sum(v[1] for v in vals)/3; rho = sum(v[2] for v in vals)/3",
                    "            vx = sum(v[3] for v in vals)/3; vy = sum(v[4] for v in vals)/3; vz = sum(v[5] for v in vals)/3",
                    "            vth = (-yc*vx + xc*vy) / rc",
                    "            vmag = math.sqrt(vx*vx+vy*vy+vz*vz)",
                    "            tt = t + 0.5*vmag*vmag/CP",
                    "            pt_loc = p * ((tt/max(1.0,t))**(GAMMA/(GAMMA-1.0)))",
                    "            dm = rho * abs(vx*nx+vy*ny+vz*nz) * da",
                    "            md += dm; area += da; w = dm if dm > 0 else da",
                    "            ptn += pt_loc*w; ttn += tt*w; psn += p*w; vzn += vz*w; vthn += vth*w",
                    "        wt = md if md > 0 else max(1e-12, area)",
                    "        vz_a, vth_a = vzn/wt, vthn/wt",
                    '        res[m] = {"mdot_360": md*n_sec, "pt": ptn/wt, "tt": ttn/wt, "ps": psn/wt, "vz": vz_a, "vth": vth_a, "alpha_deg": math.degrees(math.atan2(vth_a, max(1e-6, vz_a)))}',
                    "    return res",
                    "",
                    'ngv_res = integrate_surface("surface_ngv_stage.csv", NGV_MESH, N_NGV)',
                    'pt_inter = ngv_res["OUTLET"]["pt"]',
                    'tt_inter = ngv_res["OUTLET"]["tt"]',
                    'alpha_3d = abs(ngv_res["OUTLET"]["alpha_deg"])',
                    'print("NGV 3D Exit:", json.dumps(ngv_res, indent=2))',
                    "",
                    "def write_rotor_cfgs(tag, pt_in, tt_in, alpha_deg):",
                    "    ar = math.radians(alpha_deg); tm = math.radians(0.5 * ROT_SEC_DEG)",
                    "    uz = math.cos(ar); uth = math.sin(ar); ux = -uth*math.sin(tm); uy = uth*math.cos(tm)",
                    "    base = [",
                    '        f"% SU2 v8.1 Run 2c Rotor {tag} (alpha={alpha_deg:.2f} deg)" ,',
                    '        "SOLVER = RANS", "KIND_TURB_MODEL = SST", "MATH_PROBLEM = DIRECT",',
                    '        f"MESH_FILENAME = {ROT_MESH}", "MESH_FORMAT = SU2",',
                    '        "GRID_MOVEMENT = ROTATING_FRAME", "MOTION_ORIGIN = 0.0 0.0 0.0",',
                    '        f"ROTATION_RATE = 0.0 0.0 {OMEGA:.3f}",',
                    '        f"GAMMA_VALUE = {GAMMA:.4f}", f"GAS_CONSTANT = {R_GAS:.3f}",',
                    '        "MACH_NUMBER = 0.65", "REYNOLDS_NUMBER = 5.0e4", "REYNOLDS_LENGTH = 0.0065",',
                    '        f"FREESTREAM_PRESSURE = {PS5_PA:.2f}", f"FREESTREAM_TEMPERATURE = {tt_in:.2f}",',
                    '        f"MARKER_INLET = ( INLET, {tt_in:.2f}, {pt_in:.2f}, {ux:.5f}, {uy:.5f}, {uz:.5f} )",',
                    '        f"MARKER_OUTLET = ( OUTLET, {PS5_PA:.2f} )",',
                    '        f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {ROT_SEC_DEG:.6f}, 0.0, 0.0, 0.0 )",',
                    '        "MARKER_SHROUD = ( SHROUD )", "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",',
                    '        "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",',
                    '        "TIME_DISCRE_FLOW = EULER_IMPLICIT", "CONV_NUM_METHOD_FLOW = ROE", "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",',
                    '        "LINEAR_SOLVER = FGMRES", "LINEAR_SOLVER_PREC = ILU", "LINEAR_SOLVER_ITER = 10",',
                    '        "CFL_ADAPT = NO", "CFL_REDUCTION_TURB = 0.25", "CONV_RESIDUAL_MINVAL = -10",',
                    '        "OUTPUT_WRT_FREQ = 1000", "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",',
                    '        f"VOLUME_FILENAME = flow_{tag}", f"SURFACE_FILENAME = surface_{tag}",',
                    '        f"RESTART_FILENAME = restart_{tag}.dat", f"SOLUTION_FILENAME = restart_{tag}.dat", f"CONV_FILENAME = history_{tag}",',
                    "    ]",
                    '    Path(f"{tag}_s1.cfg").write_text("\\n".join([*base, "RESTART_SOL = NO", "MUSCL_FLOW = NO", "CFL_NUMBER = 0.20", "ITER = 3000"]) + "\\n")',
                    '    Path(f"{tag}_s2.cfg").write_text("\\n".join([*base, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.12", "ITER = 1500"]) + "\\n")',
                    "",
                    'write_rotor_cfgs("rotor_ngv_coupled_117k", pt_inter, tt_inter, alpha_3d)',
                    'write_rotor_cfgs("rotor_design_62deg_117k", 201200.0, tt_inter, 62.0)',
                    'Path("ngv_3d_summary.json").write_text(json.dumps({"ngv": ngv_res, "coupled_alpha_deg": alpha_3d}, indent=2) + "\\n")',
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        run_sh = out / "run_remote.sh"
        run_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "NPROCS_RAW=${NPROCS:-32}",
                    "MPI_RANKS=$(( NPROCS_RAW > 32 ? 32 : NPROCS_RAW ))",
                    'echo "=== Run 2c Step 1: Stationary 15-Vane ParaBlade NGV (${MPI_RANKS} MPI ranks) ==="',
                    'mpirun -np "${MPI_RANKS}" SU2_CFD ngv_stage_s1.cfg > ngv_stage_s1.log 2>&1 || echo "[WARN] ngv s1 non-zero"',
                    'if [[ -f restart_ngv_stage.dat ]]; then mpirun -np "${MPI_RANKS}" SU2_CFD ngv_stage_s2.cfg > ngv_stage_s2.log 2>&1 || echo "[WARN] ngv s2 failed"; fi',
                    "python3 couple_ngv_to_rotor.py",
                    "for TAG in rotor_ngv_coupled_117k rotor_design_62deg_117k; do",
                    '  echo "=== Run 2c Step 2: ${TAG} (${MPI_RANKS} MPI ranks) ==="',
                    '  mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s1.cfg" > "${TAG}_s1.log" 2>&1 || echo "[WARN] ${TAG} s1 non-zero"',
                    '  if [[ -f "restart_${TAG}.dat" ]]; then mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s2.cfg" > "${TAG}_s2.log" 2>&1 || echo "[WARN] ${TAG} s2 failed"; fi',
                    "done",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="SU2",
            case_name=f"{spec.engine_name}_su2_run2c_ngv_rotor",
            docker_image="kj66-su2:ubuntu2004-mpich",
            remote_command="bash run_remote.sh",
            mesh_file=str(ngv_mesh_path),
            config_files=[str(ngv_s1), str(ngv_s2), str(couple_py), str(run_sh)],
            expected_outputs=["ngv_3d_summary.json", "surface_ngv_stage.csv", "surface_rotor_ngv_coupled_117k.csv", "surface_rotor_68deg_117k.csv"],
            boundary_summary={
                "pt4_pa": st4.pt_pa,
                "tt4_k": st4.tt_k,
                "ps_inter_pa": ps_inter,
                "ps5_pa": st5.ps_pa,
                "design_rpm": spec.design_rpm,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def prepare_ngv_rotor_stage(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        ngv_mesh_path: str | Path,
        rotor_mesh_path: str | Path,
        out_dir: str | Path,
    ) -> SolverJobManifest:
        """Prepare Run 2c: 1-way coupled 3D ParaBlade NGV -> 3D ParaBlade Rotor stage at 117,000 RPM."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ngv_mesh = Path(ngv_mesh_path).name
        rotor_mesh = Path(rotor_mesh_path).name

        st4 = cycle.stations[int(StationID.TURB_INLET)]
        st5 = cycle.stations[int(StationID.TURB_EXIT)]
        r_gas = st4.cp_j_per_kg_k * (st4.gamma - 1.0) / st4.gamma
        omega = spec.design_omega_rad_s
        ngv_sector_deg = 360.0 / geom.turbine.z_ngv
        rot_sector_deg = 360.0 / geom.turbine.z_rotor
        ps_inter = 144000.0  # Inter-stage static pressure matching M4_abs ~= 0.75-0.78 (R ~= 0.315)

        ngv_base = [
            "% SU2 v8.1 Run 2c Stationary 15-Vane ParaBlade NGV (24 deg conformal periodic)",
            "SOLVER = RANS",
            "KIND_TURB_MODEL = SST",
            "MATH_PROBLEM = DIRECT",
            f"MESH_FILENAME = {ngv_mesh}",
            "MESH_FORMAT = SU2",
            "GRID_MOVEMENT = NONE",
            f"GAMMA_VALUE = {st4.gamma:.4f}",
            f"GAS_CONSTANT = {r_gas:.3f}",
            "MACH_NUMBER = 0.50",
            "REYNOLDS_NUMBER = 6.0e4",
            "REYNOLDS_LENGTH = 0.010",
            f"FREESTREAM_PRESSURE = {ps_inter:.2f}",
            f"FREESTREAM_TEMPERATURE = {st4.tt_k:.2f}",
            f"MARKER_INLET = ( INLET, {st4.tt_k:.2f}, {st4.pt_pa:.2f}, 0.0, 0.0, 1.0 )",
            f"MARKER_OUTLET = ( OUTLET, {ps_inter:.2f} )",
            f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {ngv_sector_deg:.6f}, 0.0, 0.0, 0.0 )",
            "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",
            "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",
            "TIME_DISCRE_FLOW = EULER_IMPLICIT",
            "CONV_NUM_METHOD_FLOW = ROE",
            "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",
            "LINEAR_SOLVER = FGMRES",
            "LINEAR_SOLVER_PREC = ILU",
            "LINEAR_SOLVER_ITER = 10",
            "CFL_ADAPT = NO",
            "CFL_REDUCTION_TURB = 0.25",
            "CONV_RESIDUAL_MINVAL = -10",
            "OUTPUT_WRT_FREQ = 1000",
            "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",
            "VOLUME_FILENAME = flow_ngv_stage",
            "SURFACE_FILENAME = surface_ngv_stage",
            "RESTART_FILENAME = restart_ngv_stage.dat",
            "SOLUTION_FILENAME = restart_ngv_stage.dat",
            "CONV_FILENAME = history_ngv_stage",
        ]
        ngv_s1 = out / "ngv_stage_s1.cfg"
        ngv_s1.write_text("\n".join([*ngv_base, "RESTART_SOL = NO", "MUSCL_FLOW = NO", "CFL_NUMBER = 0.35", "ITER = 2500"]) + "\n", encoding="utf-8")
        ngv_s2 = out / "ngv_stage_s2.cfg"
        ngv_s2.write_text("\n".join([*ngv_base, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.25", "ITER = 1500"]) + "\n", encoding="utf-8")

        # Rotor config generator + NGV->Rotor coupling script executed on VM after NGV converges
        couple_py = out / "couple_ngv_to_rotor.py"
        couple_py.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env python3",
                    '"""Extract 3D NGV exit swirl/Pt/Tt and generate coupled 117k RPM ParaBlade rotor configs."""',
                    "import csv, json, math",
                    "from pathlib import Path",
                    "",
                    f"GAMMA = {st4.gamma:.4f}",
                    f"R_GAS = {r_gas:.3f}",
                    "CP = GAMMA * R_GAS / (GAMMA - 1.0)",
                    f"OMEGA = {omega:.3f}",
                    f"ROT_MESH = '{rotor_mesh}'",
                    f"NGV_MESH = '{ngv_mesh}'",
                    f"ROT_SEC_DEG = {rot_sector_deg:.6f}",
                    f"N_NGV = {geom.turbine.z_ngv}",
                    f"N_ROT = {geom.turbine.z_rotor}",
                    f"PS5_PA = {st5.ps_pa:.2f}",
                    "",
                    "def integrate_surface(csv_p, su2_p, n_sec):",
                    "    lines = Path(su2_p).read_text().splitlines()",
                    '    tris = {"INLET": [], "OUTLET": []}; coords = []; i = 0',
                    "    while i < len(lines):",
                    "        s = lines[i].strip()",
                    '        if s.startswith("NPOIN="):',
                    '            n = int(s.split("=")[1])',
                    "            for j in range(1, n + 1):",
                    "                p = lines[i + j].split(); coords.append((float(p[0]), float(p[1]), float(p[2])))",
                    "            i += n",
                    '        elif s.startswith("MARKER_TAG="):',
                    '            tag = s.split("=")[1].strip(); ne = int(lines[i+1].split("=")[1].strip())',
                    "            if tag in tris:",
                    "                for k in range(ne): tris[tag].append([int(x) for x in lines[i+2+k].split()[1:4]])",
                    "            i += ne + 1",
                    "        i += 1",
                    "    nodes = {}",
                    "    with Path(csv_p).open() as fh:",
                    "        for r in csv.DictReader(fh):",
                    '            nodes[int(r["PointID"])] = (float(r["Pressure"]), float(r["Temperature"]), float(r["Density"]), float(r["Velocity_x"]), float(r["Velocity_y"]), float(r["Velocity_z"]))',
                    "    res = {}",
                    '    for m in ("INLET", "OUTLET"):',
                    "        md = ptn = ttn = psn = vzn = vthn = area = 0.0",
                    "        for p0, p1, p2 in tris[m]:",
                    "            if not (p0 in nodes and p1 in nodes and p2 in nodes): continue",
                    "            x0,y0,z0 = coords[p0]; x1,y1,z1 = coords[p1]; x2,y2,z2 = coords[p2]",
                    "            ax,ay,az = x1-x0,y1-y0,z1-z0; bx,by,bz = x2-x0,y2-y0,z2-z0",
                    "            nx,ny,nz = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx",
                    "            da = 0.5*math.sqrt(nx*nx+ny*ny+nz*nz)",
                    "            if da <= 0: continue",
                    "            nx/=2*da; ny/=2*da; nz/=2*da",
                    "            xc, yc = (x0+x1+x2)/3.0, (y0+y1+y2)/3.0; rc = max(1e-9, math.hypot(xc, yc))",
                    "            vals = [nodes[p0], nodes[p1], nodes[p2]]",
                    "            p = sum(v[0] for v in vals)/3; t = sum(v[1] for v in vals)/3; rho = sum(v[2] for v in vals)/3",
                    "            vx = sum(v[3] for v in vals)/3; vy = sum(v[4] for v in vals)/3; vz = sum(v[5] for v in vals)/3",
                    "            vth = (-yc*vx + xc*vy) / rc",
                    "            vmag = math.sqrt(vx*vx+vy*vy+vz*vz)",
                    "            tt = t + 0.5*vmag*vmag/CP",
                    "            pt_loc = p * ((tt/max(1.0,t))**(GAMMA/(GAMMA-1.0)))",
                    "            dm = rho * abs(vx*nx+vy*ny+vz*nz) * da",
                    "            md += dm; area += da; w = dm if dm > 0 else da",
                    "            ptn += pt_loc*w; ttn += tt*w; psn += p*w; vzn += vz*w; vthn += vth*w",
                    "        wt = md if md > 0 else max(1e-12, area)",
                    "        vz_a, vth_a = vzn/wt, vthn/wt",
                    '        res[m] = {"mdot_360": md*n_sec, "pt": ptn/wt, "tt": ttn/wt, "ps": psn/wt, "vz": vz_a, "vth": vth_a, "alpha_deg": math.degrees(math.atan2(vth_a, max(1e-6, vz_a)))}',
                    "    return res",
                    "",
                    'ngv_res = integrate_surface("surface_ngv_stage.csv", NGV_MESH, N_NGV)',
                    'pt_inter = ngv_res["OUTLET"]["pt"]',
                    'tt_inter = ngv_res["OUTLET"]["tt"]',
                    'alpha_3d = abs(ngv_res["OUTLET"]["alpha_deg"])',
                    'print("NGV 3D Exit:", json.dumps(ngv_res, indent=2))',
                    "",
                    "def write_rotor_cfgs(tag, pt_in, tt_in, alpha_deg):",
                    "    ar = math.radians(alpha_deg); tm = math.radians(0.5 * ROT_SEC_DEG)",
                    "    uz = math.cos(ar); uth = math.sin(ar); ux = -uth*math.sin(tm); uy = uth*math.cos(tm)",
                    "    base = [",
                    '        f"% SU2 v8.1 Run 2c Rotor {tag} (alpha={alpha_deg:.2f} deg)" ,',
                    '        "SOLVER = RANS", "KIND_TURB_MODEL = SST", "MATH_PROBLEM = DIRECT",',
                    '        f"MESH_FILENAME = {ROT_MESH}", "MESH_FORMAT = SU2",',
                    '        "GRID_MOVEMENT = ROTATING_FRAME", "MOTION_ORIGIN = 0.0 0.0 0.0",',
                    '        f"ROTATION_RATE = 0.0 0.0 {OMEGA:.3f}",',
                    '        f"GAMMA_VALUE = {GAMMA:.4f}", f"GAS_CONSTANT = {R_GAS:.3f}",',
                    '        "MACH_NUMBER = 0.65", "REYNOLDS_NUMBER = 5.0e4", "REYNOLDS_LENGTH = 0.0065",',
                    '        f"FREESTREAM_PRESSURE = {PS5_PA:.2f}", f"FREESTREAM_TEMPERATURE = {tt_in:.2f}",',
                    '        f"MARKER_INLET = ( INLET, {tt_in:.2f}, {pt_in:.2f}, {ux:.5f}, {uy:.5f}, {uz:.5f} )",',
                    '        f"MARKER_OUTLET = ( OUTLET, {PS5_PA:.2f} )",',
                    '        f"MARKER_PERIODIC = ( PERIODIC_1, PERIODIC_2, 0.0, 0.0, 0.0, 0.0, 0.0, {ROT_SEC_DEG:.6f}, 0.0, 0.0, 0.0 )",',
                    '        "MARKER_SHROUD = ( SHROUD )", "MARKER_HEATFLUX = ( WALL, 0.0, SHROUD, 0.0 )",',
                    '        "MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )",',
                    '        "TIME_DISCRE_FLOW = EULER_IMPLICIT", "CONV_NUM_METHOD_FLOW = ROE", "CONV_NUM_METHOD_TURB = SCALAR_UPWIND",',
                    '        "LINEAR_SOLVER = FGMRES", "LINEAR_SOLVER_PREC = ILU", "LINEAR_SOLVER_ITER = 10",',
                    '        "CFL_ADAPT = NO", "CFL_REDUCTION_TURB = 0.25", "CONV_RESIDUAL_MINVAL = -10",',
                    '        "OUTPUT_WRT_FREQ = 1000", "OUTPUT_FILES = ( RESTART, SURFACE_CSV )",',
                    '        f"VOLUME_FILENAME = flow_{tag}", f"SURFACE_FILENAME = surface_{tag}",',
                    '        f"RESTART_FILENAME = restart_{tag}.dat", f"SOLUTION_FILENAME = restart_{tag}.dat", f"CONV_FILENAME = history_{tag}",',
                    "    ]",
                    '    Path(f"{tag}_s1.cfg").write_text("\\n".join([*base, "RESTART_SOL = NO", "MUSCL_FLOW = NO", "CFL_NUMBER = 0.20", "ITER = 3000"]) + "\\n")',
                    '    Path(f"{tag}_s2.cfg").write_text("\\n".join([*base, "RESTART_SOL = YES", "MUSCL_FLOW = YES", "SLOPE_LIMITER_FLOW = VENKATAKRISHNAN", "CFL_NUMBER = 0.12", "ITER = 1500"]) + "\\n")',
                    "",
                    'write_rotor_cfgs("rotor_ngv_coupled_117k", pt_inter, tt_inter, alpha_3d)',
                    'write_rotor_cfgs("rotor_design_62deg_117k", 201200.0, tt_inter, 62.0)',
                    'Path("ngv_3d_summary.json").write_text(json.dumps({"ngv": ngv_res, "coupled_alpha_deg": alpha_3d}, indent=2) + "\\n")',
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        run_sh = out / "run_remote.sh"
        run_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "NPROCS_RAW=${NPROCS:-32}",
                    "MPI_RANKS=$(( NPROCS_RAW > 32 ? 32 : NPROCS_RAW ))",
                    'echo "=== Run 2c Step 1: Stationary 15-Vane ParaBlade NGV (${MPI_RANKS} MPI ranks) ==="',
                    'mpirun -np "${MPI_RANKS}" SU2_CFD ngv_stage_s1.cfg > ngv_stage_s1.log 2>&1 || echo "[WARN] ngv s1 non-zero"',
                    'if [[ -f restart_ngv_stage.dat ]]; then mpirun -np "${MPI_RANKS}" SU2_CFD ngv_stage_s2.cfg > ngv_stage_s2.log 2>&1 || echo "[WARN] ngv s2 failed"; fi',
                    "python3 couple_ngv_to_rotor.py",
                    "for TAG in rotor_ngv_coupled_117k rotor_design_62deg_117k; do",
                    '  echo "=== Run 2c Step 2: ${TAG} (${MPI_RANKS} MPI ranks) ==="',
                    '  mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s1.cfg" > "${TAG}_s1.log" 2>&1 || echo "[WARN] ${TAG} s1 non-zero"',
                    '  if [[ -f "restart_${TAG}.dat" ]]; then mpirun -np "${MPI_RANKS}" SU2_CFD "${TAG}_s2.cfg" > "${TAG}_s2.log" 2>&1 || echo "[WARN] ${TAG} s2 failed"; fi',
                    "done",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="SU2",
            case_name=f"{spec.engine_name}_su2_run2c_ngv_rotor",
            docker_image="kj66-su2:ubuntu2004-mpich",
            remote_command="bash run_remote.sh",
            mesh_file=str(ngv_mesh_path),
            config_files=[str(ngv_s1), str(ngv_s2), str(couple_py), str(run_sh)],
            expected_outputs=["ngv_3d_summary.json", "surface_ngv_stage.csv", "surface_rotor_ngv_coupled_117k.csv", "surface_rotor_68deg_117k.csv"],
            boundary_summary={
                "pt4_pa": st4.pt_pa,
                "tt4_k": st4.tt_k,
                "ps_inter_pa": ps_inter,
                "ps5_pa": st5.ps_pa,
                "design_rpm": spec.design_rpm,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def parse_results(
        self,
        run_dir: str | Path,
        max_mass_rel_err: float = 0.02,
        enforce_physics_gate: bool = False,
    ) -> ComponentMaps:
        """Parse remote SU2 speed-line summary CSV into canonical ComponentMaps for cycle/ feedback."""
        csv_path = Path(run_dir) / "su2_speedlines.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected SU2 speed-line CSV not found: {csv_path}")

        grouped: dict[tuple[str, float], list[tuple[float, float, float, float]]] = {}
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                comp_type = row["component"].strip().lower()
                rpm = float(row["rpm"])
                nc = float(row["nc_frac"])
                mdot = float(row["mdot_corr_kg_s"])
                pr = float(row["pr"])
                eta = float(row["eta_is"])
                if enforce_physics_gate:
                    m_err = float(row.get("mass_rel_err", 0.0))
                    if m_err > max_mass_rel_err or not (0.40 < eta < 0.96) or not (1.1 < pr < 3.8):
                        continue
                grouped.setdefault((comp_type, rpm), []).append((nc, mdot, pr, eta))

        comp_lines: list[SpeedLine] = []
        turb_lines: list[SpeedLine] = []
        for (comp_type, rpm), pts in sorted(grouped.items()):
            pts.sort(key=lambda x: x[1])
            line = SpeedLine(
                nc_frac=pts[0][0],
                rpm=rpm,
                mdot_corr_kg_s=[p[1] for p in pts],
                pr=[p[2] for p in pts],
                eta_is=[p[3] for p in pts],
            )
            if comp_type == "compressor":
                comp_lines.append(line)
            else:
                turb_lines.append(line)

        return ComponentMaps(source="su2_cfd", compressor_lines=comp_lines, turbine_lines=turb_lines)
