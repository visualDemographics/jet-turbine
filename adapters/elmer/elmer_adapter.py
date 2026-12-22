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

        # Extract exact bearing-journal node IDs from Gmsh v2.2 .msh for SpringAssembly Target Nodes
        front_nodes: list[int] = []
        rear_nodes: list[int] = []
        msh_file = Path(mesh_path)
        if msh_file.exists():
            mlines = msh_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            in_nodes = False
            for idx, ml in enumerate(mlines):
                s = ml.strip()
                if s == "$Nodes":
                    in_nodes = True
                    continue
                if s == "$EndNodes":
                    break
                if in_nodes:
                    parts = s.split()
                    if len(parts) == 4:
                        nid = int(parts[0])
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        r = (x * x + y * y) ** 0.5
                        if r <= 0.0045:  # 8 mm bearing journal (r = 4.0 mm)
                            if 0.041 <= z <= 0.0479:
                                front_nodes.append(nid)
                            elif 0.1351 <= z <= 0.142:
                                rear_nodes.append(nid)
        k_front = k_brg_n_m / max(len(front_nodes), 1)
        k_rear = k_brg_n_m / max(len(rear_nodes), 1)
        bc_lines: list[str] = []
        if front_nodes and rear_nodes:
            bc_lines.extend([
                "! Front ISO 608 C3 bearing (z=41..47.9mm, radial + axial springs via SpringAssembly Target Nodes)",
                "Boundary Condition 1",
                '  Name = "Front_ISO_608_Bearing"',
                f"  Target Nodes({len(front_nodes)}) = " + " ".join(str(n) for n in front_nodes),
                f"  Spring 1 = Real {k_front:.6e}",
                f"  Spring 2 = Real {k_front:.6e}",
                f"  Spring 3 = Real {k_front:.6e}",
                "End",
                "! Rear ISO 608 C3 bearing (z=135.1..142mm, radial-only springs via SpringAssembly Target Nodes)",
                "Boundary Condition 2",
                '  Name = "Rear_ISO_608_Bearing"',
                f"  Target Nodes({len(rear_nodes)}) = " + " ".join(str(n) for n in rear_nodes),
                f"  Spring 1 = Real {k_rear:.6e}",
                f"  Spring 2 = Real {k_rear:.6e}",
                "End",
            ])
        else:
            bc_lines.extend([
                "Boundary Condition 1",
                '  Name = "Fallback_Bore"',
                "  Target Boundaries(1) = 1",
                f"  Spring 1 = Real {k_area_n_m3:.4e}",
                "End",
            ])

        sif_path = out / "case.sif"
        sif_path.write_text(
            "\n".join(
                [
                    "! Elmer FEM Bearing-Supported 3D Modal Deck (KJ-66 Inertia Shaft + ISO 608 Target-Node Springs)",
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
                    *bc_lines,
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
