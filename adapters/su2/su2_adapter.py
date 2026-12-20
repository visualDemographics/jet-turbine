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

    def parse_results(self, run_dir: str | Path) -> ComponentMaps:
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
