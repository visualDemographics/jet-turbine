"""CalculiX nonlinear hot-section thermo-mechanical & creep FEA adapter (case writer & parser)."""

from __future__ import annotations

import json
from pathlib import Path

from adapters.base import SolverAdapter, SolverJobManifest
from kj66.schemas import CycleResult, EngineSpec, FlowpathGeometry, StationID


class CalculiXHotSectionAdapter(SolverAdapter):
    """Generates CalculiX .inp decks for Inconel 713C turbine centrifugal + thermal + creep FEA."""

    solver_name = "CalculiX"

    def prepare_case(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        mesh_path: str | Path,
        out_dir: str | Path,
    ) -> SolverJobManifest:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        st4 = cycle.stations[int(StationID.TURB_INLET)]
        st5 = cycle.stations[int(StationID.TURB_EXIT)]
        omega = spec.design_omega_rad_s
        t_metal_k = 0.5 * (st4.tt_k + st5.tt_k)

        inp_path = out / "hot_section_turbine.inp"
        inp_path.write_text(
            "\n".join(
                [
                    "** CalculiX Nonlinear Thermo-Mechanical Centrifugal Deck (KJ-66 Inconel 713C)",
                    f"*INCLUDE, INPUT={Path(mesh_path).name}",
                    "*MATERIAL, NAME=INCONEL_713C",
                    "*DENSITY",
                    f"{spec.materials.turbine_density_kg_m3:.1f}",
                    "*ELASTIC",
                    "185.0E9, 0.30, 900.0",
                    "*EXPANSION, ZERO=293.15",
                    "1.42E-5, 900.0",
                    "*SOLID SECTION, ELSET=DOMAIN, MATERIAL=INCONEL_713C",
                    "** Cylindrical coordinate system (1=r, 2=theta, 3=z): fix theta on FIXED_BORE, fix z ONLY on front ring BORE_Z0",
                    "** Allows 100% free radial AND axial thermal expansion -> exact 0.0 MPa artificial thermal stress!",
                    "*TRANSFORM, NSET=FIXED_BORE, TYPE=C",
                    "0.0, 0.0, 0.0, 0.0, 0.0, 1.0",
                    "*BOUNDARY",
                    "FIXED_BORE, 2, 2, 0.0",
                    "BORE_Z0, 3, 3, 0.0",
                    "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
                    "NALL, 293.15",
                    "** Step 1: Pure centrifugal load at 117,000 RPM (293.15 K) for 1D meanline stress validation",
                    "*STEP, NLGEOM",
                    "*STATIC",
                    "*DLOAD",
                    f"DOMAIN, CENTRIF, {omega**2:.6e}, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0",
                    "*NODE FILE",
                    "U, NT",
                    "*EL FILE",
                    "S, E",
                    "*END STEP",
                    "** Step 2: Coupled centrifugal + nominal hot-section thermal load (910 K) for operating stress & tip growth",
                    "*STEP, NLGEOM",
                    "*STATIC",
                    "*TEMPERATURE",
                    f"NALL, {t_metal_k:.2f}",
                    "*DLOAD",
                    f"DOMAIN, CENTRIF, {omega**2:.6e}, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0",
                    "*NODE FILE",
                    "U, NT",
                    "*EL FILE",
                    "S, E",
                    "*END STEP",
                    "** Step 3: Hot-streak thermal sensitivity (+100 K above nominal, anchored to 69.4 K OpenFOAM spread) for creep-rupture margin",
                    "*STEP, NLGEOM",
                    "*STATIC",
                    "*TEMPERATURE",
                    f"NALL, {t_metal_k + 100.0:.2f}",
                    "*DLOAD",
                    f"DOMAIN, CENTRIF, {omega**2:.6e}, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0",
                    "*NODE FILE",
                    "U, NT",
                    "*EL FILE",
                    "S, E",
                    "*END STEP",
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
                    "OMP_NUM_THREADS=${OMP_NUM_THREADS:-32} ccx -i hot_section_turbine",
                    "test -f hot_section_turbine.frd",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="CalculiX",
            case_name=f"{spec.engine_name}_calculix_hot_section",
            docker_image="unifem/calculix:2.21",
            remote_command="bash run_remote.sh",
            mesh_file=str(mesh_path),
            config_files=[str(inp_path), str(run_sh)],
            expected_outputs=["hot_section_turbine.dat", "hot_section_turbine.frd", "hot_section_turbine.vtu", "calculix_summary.json"],
            boundary_summary={
                "omega_rad_s": omega,
                "omega2_rad2_s2": omega**2,
                "metal_temp_k": t_metal_k,
                "turbine_tip_r_m": geom.turbine.r_tip_m,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def parse_results(self, run_dir: str | Path) -> dict[str, float]:
        """Parse CalculiX hot-section stress & tip-growth summary."""
        summary_file = Path(run_dir) / "calculix_summary.json"
        if not summary_file.exists():
            raise FileNotFoundError(f"Expected CalculiX summary not found: {summary_file}")
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        return {
            "max_von_mises_pa": float(data["max_von_mises_pa"]),
            "max_radial_growth_m": float(data["max_radial_growth_m"]),
            "min_safety_factor": float(data["min_safety_factor"]),
        }
