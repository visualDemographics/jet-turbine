"""Elmer FEM linear thermo-elasticity, liner radiation, and prestressed modal adapter."""

from __future__ import annotations

from pathlib import Path

from adapters.base import SolverAdapter, SolverJobManifest
from kj66.schemas import CycleResult, EngineSpec, FlowpathGeometry, StationID


class ElmerThermoModalAdapter(SolverAdapter):
    """Generates Elmer FEM case.sif decks sharing Gmsh meshes and ParaView VTU outputs."""

    solver_name = "ElmerFEM"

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
        # ISO 608 C3 bearing radial stiffness (k = 1.5e7 N/m over pi * 8mm * 7mm seat area = 1.759e-4 m^2)
        k_brg_n_m = 1.5e7
        d_brg_m = spec.geometry.shaft_bearing_journal_d_m
        w_brg_m = 0.007
        k_area_n_m3 = k_brg_n_m / (3.141592653589793 * d_brg_m * w_brg_m)

        sif_path = out / "case.sif"
        sif_path.write_text(
            "\n".join(
                [
                    "! Elmer FEM Bearing-Supported 3D Modal Deck (KJ-66 Stepped Shaft + ISO 608 Springs)",
                    "Header",
                    '  Mesh DB "." "elmer_mesh"',
                    "End",
                    "Simulation",
                    "  Simulation Type = Steady State",
                    "  Output File = kj66_elmer.result",
                    "  Post File = kj66_elmer.vtu",
                    "End",
                    "Material 1",
                    f'  Name = "{spec.materials.shaft_material}"',
                    f"  Density = {spec.materials.shaft_density_kg_m3:.1f}",
                    f"  Youngs Modulus = {spec.materials.shaft_youngs_modulus_pa:.3e}",
                    f"  Poisson Ratio = {spec.materials.shaft_poisson_ratio:.3f}",
                    "  Heat Conductivity = 42.0",
                    "  Emissivity = 0.75",
                    "End",
                    "Solver 1",
                    '  Equation = "Stress Analysis"',
                    '  Procedure = "StressSolve" "StressSolver"',
                    '  Variable = "Displacement"',
                    "  Variable DOFs = 3",
                    "  Eigen Analysis = True",
                    "  Eigen System Values = 10",
                    "  Eigen System Select = Smallest Magnitude",
                    "  Linear System Solver = Direct",
                    "  Linear System Direct Method = Banded",
                    "End",
                    "Solver 2",
                    '  Equation = "Spring Assembly"',
                    '  Procedure = "SpringAssembly" "SpringAssembler"',
                    "  Exec Solver = Before Timestep",
                    "End",
                    "Equation 1",
                    "  Active Solvers(2) = 1 2",
                    "End",
                    "Body 1",
                    "  Target Bodies(1) = 1",
                    "  Equation = 1",
                    "  Material = 1",
                    "End",
                    "! ISO 608 C3 bearing springs (front z=41..47.9mm, rear z=135.1..142mm, k=1.5e7 N/m each)",
                    "Boundary Condition 1",
                    '  Name = "ISO_608_Bearing_Springs"',
                    "  Target Boundaries(1) = 1",
                    f'  Spring 1 = Variable Coordinate 3; Real MATC "if ((tx >= 0.041 & tx <= 0.0479) | (tx >= 0.1351 & tx <= 0.142)) {{ {k_area_n_m3:.4e} }} else {{ 0.0 }}"',
                    f'  Spring 2 = Variable Coordinate 3; Real MATC "if ((tx >= 0.041 & tx <= 0.0479) | (tx >= 0.1351 & tx <= 0.142)) {{ {k_area_n_m3:.4e} }} else {{ 0.0 }}"',
                    f'  Spring 3 = Variable Coordinate 3; Real MATC "if (tx >= 0.041 & tx <= 0.0479) {{ {k_area_n_m3:.4e} }} else {{ 0.0 }}"',
                    "End",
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
                    f"ElmerGrid 14 2 {Path(mesh_path).name} -out elmer_mesh",
                    "ElmerSolver case.sif",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="ElmerFEM",
            case_name=f"{spec.engine_name}_elmer_thermo_modal",
            docker_image="elmerfem/elmer:latest",
            remote_command="bash run_remote.sh",
            mesh_file=str(mesh_path),
            config_files=[str(sif_path), str(run_sh)],
            expected_outputs=["kj66_elmer.vtu", "eigenvalues.dat"],
            boundary_summary={
                "design_rpm": spec.design_rpm,
                "tt4_k": st4.tt_k,
                "shaft_length_m": geom.nozzle_casing.shaft_total_length_m,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def parse_results(self, run_dir: str | Path) -> dict[str, list[float]]:
        """Parse Elmer FEM eigenvalues.dat into modal frequencies [Hz] and [RPM]."""
        eig_file = Path(run_dir) / "eigenvalues.dat"
        if not eig_file.exists():
            raise FileNotFoundError(f"Expected Elmer eigenvalues file not found: {eig_file}")
        freqs_hz: list[float] = []
        for line in eig_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("!"):
                continue
            parts = s.split()
            freqs_hz.append(float(parts[-1]))
        return {
            "modal_freqs_hz": freqs_hz,
            "modal_speeds_rpm": [f * 60.0 for f in freqs_hz],
        }
