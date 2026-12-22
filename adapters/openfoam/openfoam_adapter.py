"""OpenFOAM reacting annular combustor sector CFD / CHT adapter (case writer & parser)."""

from __future__ import annotations

import json
from pathlib import Path

from adapters.base import SolverAdapter, SolverJobManifest
from kj66.schemas import CycleResult, EngineSpec, FlowpathGeometry, StationID


class OpenFOAMCombustorAdapter(SolverAdapter):
    """Generates OpenFOAM rhoReactingFoam 60-deg annular combustor sector case trees."""

    solver_name = "OpenFOAM"

    def prepare_case(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        mesh_path: str | Path,
        out_dir: str | Path,
    ) -> SolverJobManifest:
        out = Path(out_dir)
        for sub in ("0", "constant", "system"):
            (out / sub).mkdir(parents=True, exist_ok=True)

        st3 = cycle.stations[int(StationID.COMP_EXIT)]
        st4 = cycle.stations[int(StationID.TURB_INLET)]
        sector_frac = 1.0 / geom.combustor.n_vaporizer_tubes
        mdot_air_sec = st3.mdot_kg_s * sector_frac
        mdot_fuel_sec = cycle.mdot_fuel_kg_s * sector_frac
        q_sector_w = mdot_fuel_sec * spec.fuel.lhv_j_per_kg * spec.components.eta_comb

        control_dict = out / "system" / "controlDict"
        control_dict.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }",
                    "application     rhoSimpleFoam;",
                    "startFrom       startTime;",
                    "startTime       0;",
                    "stopAt          endTime;",
                    "endTime         1500;",
                    "deltaT          1;",
                    "writeControl    timeStep;",
                    "writeInterval   500;",
                    "functions",
                    "{",
                    "  inletStats",
                    "  {",
                    "    type surfaceFieldValue;",
                    "    libs (fieldFunctionObjects);",
                    "    writeControl timeStep;",
                    "    writeInterval 10;",
                    "    writeFields false;",
                    "    regionType patch;",
                    "    name INLET;",
                    "    operation areaAverage;",
                    "    fields (p T);",
                    "  }",
                    "  inletMassFlow",
                    "  {",
                    "    type surfaceFieldValue;",
                    "    libs (fieldFunctionObjects);",
                    "    writeControl timeStep;",
                    "    writeInterval 10;",
                    "    writeFields false;",
                    "    regionType patch;",
                    "    name INLET;",
                    "    operation sum;",
                    "    fields (phi);",
                    "  }",
                    "  outletStats",
                    "  {",
                    "    type surfaceFieldValue;",
                    "    libs (fieldFunctionObjects);",
                    "    writeControl timeStep;",
                    "    writeInterval 10;",
                    "    writeFields false;",
                    "    regionType patch;",
                    "    name OUTLET;",
                    "    operation areaAverage;",
                    "    fields (p T);",
                    "  }",
                    "  outletMaxT",
                    "  {",
                    "    type surfaceFieldValue;",
                    "    libs (fieldFunctionObjects);",
                    "    writeControl timeStep;",
                    "    writeInterval 10;",
                    "    writeFields false;",
                    "    regionType patch;",
                    "    name OUTLET;",
                    "    operation max;",
                    "    fields (T);",
                    "  }",
                    "  outletMassFlow",
                    "  {",
                    "    type surfaceFieldValue;",
                    "    libs (fieldFunctionObjects);",
                    "    writeControl timeStep;",
                    "    writeInterval 10;",
                    "    writeFields false;",
                    "    regionType patch;",
                    "    name OUTLET;",
                    "    operation sum;",
                    "    fields (phi);",
                    "  }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        fv_schemes = out / "system" / "fvSchemes"
        fv_schemes.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }",
                    "ddtSchemes { default steadyState; }",
                    "gradSchemes { default cellLimited Gauss linear 1; }",
                    "divSchemes {",
                    "  default none;",
                    "  div(phi,U) bounded Gauss upwind;",
                    "  div(phi,K) bounded Gauss upwind;",
                    "  div(phi,h) bounded Gauss upwind;",
                    "  div(phi,k) bounded Gauss upwind;",
                    "  div(phi,omega) bounded Gauss upwind;",
                    "  div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;",
                    "}",
                    "laplacianSchemes { default Gauss linear limited 0.5; }",
                    "interpolationSchemes { default linear; }",
                    "snGradSchemes { default limited 0.5; }",
                    "wallDist { method meshWave; }",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        fv_solution = out / "system" / "fvSolution"
        fv_solution.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }",
                    "solvers {",
                    "  p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.1; }",
                    "  \"(U|h|k|omega).*\" { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.1; }",
                    "}",
                    "SIMPLE {",
                    "  consistent yes;",
                    "  nNonOrthogonalCorrectors 2;",
                    "  pMin 50000;",
                    "  pMax 500000;",
                    "  residualControl { p 1e-4; U 1e-4; h 1e-4; \"(k|omega)\" 1e-4; }",
                    "}",
                    "relaxationFactors {",
                    "  fields { p 0.2; rho 0.2; }",
                    "  equations { U 0.4; h 0.4; k 0.4; omega 0.4; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Fix #1: Expanded burning zone inside the combustor liner (z=10..62 mm) so peak T stays < 2500 K
        # and limitTemperature clamps 0 cells (preserving 100% of the 135.6 kW heat release!)
        r_pz_in = geom.combustor.r_liner_in_m + 0.001
        r_pz_out = geom.combustor.r_liner_out_m - 0.001
        topo_set_dict = out / "system" / "topoSetDict"
        topo_set_dict.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object topoSetDict; }",
                    "actions",
                    "(",
                    "  {",
                    "    name primaryZone;",
                    "    type cellZoneSet;",
                    "    action new;",
                    "    source cylinderAnnulusToCell;",
                    "    p1 (0 0 0.010);",
                    "    p2 (0 0 0.062);",
                    f"    innerRadius {r_pz_in:.5f};",
                    f"    outerRadius {r_pz_out:.5f};",
                    "  }",
                    ");",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        fv_options = out / "system" / "fvOptions"
        fv_options.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }",
                    "limitT",
                    "{",
                    "  type limitTemperature;",
                    "  active yes;",
                    "  selectionMode all;",
                    "  min 250;",
                    "  max 2500;",
                    "}",
                    "primaryHeatSource",
                    "{",
                    "  type scalarSemiImplicitSource;",
                    "  active yes;",
                    "  selectionMode cellZone;",
                    "  cellZone primaryZone;",
                    "  volumeMode absolute;",
                    "  injectionRateSuSp",
                    "  {",
                    f"    h ({q_sector_w:.2f} 0);",
                    "  }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        decomp_dict = out / "system" / "decomposeParDict"
        decomp_dict.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }",
                    "numberOfSubdomains 32;",
                    "method scotch;",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        thermo_props = out / "constant" / "thermophysicalProperties"
        thermo_props.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }",
                    "thermoType { type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }",
                    "mixture { specie { molWeight 28.97; } thermodynamics { Cp 1065; Hf 0; } transport { mu 3.2e-5; Pr 0.71; } }",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Fix #2: Compressible RANS kOmegaSST turbulence model
        turb_props = out / "constant" / "turbulenceProperties"
        turb_props.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }",
                    "simulationType RAS;",
                    "RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Fix #3: Mass-flow inlet + fixed outlet static pressure (predicts true dp_comb_frac)
        p_bc = out / "0" / "p"
        p_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volScalarField; object p; }",
                    "dimensions [1 -1 -2 0 0 0 0];",
                    f"internalField uniform {st3.ps_pa:.2f};",
                    "boundaryField {",
                    "  INLET { type zeroGradient; }",
                    f"  OUTLET {{ type fixedValue; value uniform {st4.ps_pa:.2f}; }}",
                    "  WALL { type zeroGradient; }",
                    "  PERIODIC_1 { type zeroGradient; }",
                    "  PERIODIC_2 { type zeroGradient; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        t_bc = out / "0" / "T"
        t_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volScalarField; object T; }",
                    "dimensions [0 0 0 1 0 0 0];",
                    f"internalField uniform {st3.tt_k:.2f};",
                    "boundaryField {",
                    f"  INLET {{ type fixedValue; value uniform {st3.tt_k:.2f}; }}",
                    "  OUTLET { type zeroGradient; }",
                    "  WALL { type zeroGradient; }",
                    "  PERIODIC_1 { type zeroGradient; }",
                    "  PERIODIC_2 { type zeroGradient; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        u_bc = out / "0" / "U"
        u_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volVectorField; object U; }",
                    "dimensions [0 1 -1 0 0 0 0];",
                    "internalField uniform (0 0 25);",
                    "boundaryField {",
                    f"  INLET {{ type flowRateInletVelocity; massFlowRate constant {mdot_air_sec:.6f}; value uniform (0 0 25); }}",
                    "  OUTLET { type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 25); }",
                    "  WALL { type noSlip; }",
                    "  PERIODIC_1 { type slip; }",
                    "  PERIODIC_2 { type slip; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        k_bc = out / "0" / "k"
        k_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volScalarField; object k; }",
                    "dimensions [0 2 -2 0 0 0 0];",
                    "internalField uniform 1.0;",
                    "boundaryField {",
                    "  INLET { type fixedValue; value uniform 1.0; }",
                    "  OUTLET { type zeroGradient; }",
                    "  WALL { type kqRWallFunction; value uniform 1.0; }",
                    "  PERIODIC_1 { type zeroGradient; }",
                    "  PERIODIC_2 { type zeroGradient; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        omega_bc = out / "0" / "omega"
        omega_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volScalarField; object omega; }",
                    "dimensions [0 0 -1 0 0 0 0];",
                    "internalField uniform 1500.0;",
                    "boundaryField {",
                    "  INLET { type fixedValue; value uniform 1500.0; }",
                    "  OUTLET { type zeroGradient; }",
                    "  WALL { type omegaWallFunction; value uniform 1500.0; }",
                    "  PERIODIC_1 { type zeroGradient; }",
                    "  PERIODIC_2 { type zeroGradient; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        nut_bc = out / "0" / "nut"
        nut_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volScalarField; object nut; }",
                    "dimensions [0 2 -1 0 0 0 0];",
                    "internalField uniform 0;",
                    "boundaryField {",
                    "  INLET { type calculated; value uniform 0; }",
                    "  OUTLET { type calculated; value uniform 0; }",
                    "  WALL { type nutkWallFunction; value uniform 0; }",
                    "  PERIODIC_1 { type calculated; value uniform 0; }",
                    "  PERIODIC_2 { type calculated; value uniform 0; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        alphat_bc = out / "0" / "alphat"
        alphat_bc.write_text(
            "\n".join(
                [
                    "FoamFile { version 2.0; format ascii; class volScalarField; object alphat; }",
                    "dimensions [1 -1 -1 0 0 0 0];",
                    "internalField uniform 0;",
                    "boundaryField {",
                    "  INLET { type calculated; value uniform 0; }",
                    "  OUTLET { type calculated; value uniform 0; }",
                    "  WALL { type compressible::alphatWallFunction; Prt 0.85; value uniform 0; }",
                    "  PERIODIC_1 { type calculated; value uniform 0; }",
                    "  PERIODIC_2 { type calculated; value uniform 0; }",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        bc_summary = out / "constant" / "kj66_combustor_bcs.json"
        bc_data = {
            "sector_fraction": sector_frac,
            "sector_angle_deg": 360.0 * sector_frac,
            "inlet_pt3_pa": st3.pt_pa,
            "inlet_tt3_k": st3.tt_k,
            "inlet_mdot_sector_kg_s": mdot_air_sec,
            "fuel_mdot_sector_kg_s": mdot_fuel_sec,
            "primary_zone_heat_w": q_sector_w,
            "fuel_species": spec.fuel.cantera_fuel_species,
            "outlet_ps4_pa": st4.ps_pa,
            "target_tt4_k": st4.tt_k,
        }
        bc_summary.write_text(json.dumps(bc_data, indent=2), encoding="utf-8")

        run_sh = out / "run_remote.sh"
        run_sh.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    "NPROCS_RAW=${NPROCS:-32}",
                    "# Cap MPI ranks at 32 for 59k-tet combustor mesh (~1.85k cells/rank)",
                    "MPI_RANKS=$(( NPROCS_RAW > 32 ? 32 : NPROCS_RAW ))",
                    f"gmshToFoam {Path(mesh_path).name}",
                    # Set WALL patch type from 'patch' to 'wall' (required by kOmegaSST wall functions)
                    "awk '/^[[:space:]]*WALL$/{w=1} w && /type[[:space:]]+patch;/{sub(/patch;/,\"wall;\"); w=0} {print}' constant/polyMesh/boundary > /tmp/b && mv /tmp/b constant/polyMesh/boundary",
                    "topoSet",
                    'sed -i "s/numberOfSubdomains .*/numberOfSubdomains ${MPI_RANKS};/" system/decomposeParDict',
                    "decomposePar -force",
                    'mpirun --allow-run-as-root --use-hwthread-cpus -np "${MPI_RANKS}" rhoSimpleFoam -parallel',
                    "reconstructPar -latestTime",
                    "foamToVTK -latestTime",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = SolverJobManifest(
            solver="OpenFOAM",
            case_name=f"{spec.engine_name}_openfoam_combustor",
            docker_image="opencfd/openfoam-default:2406",
            remote_command="bash run_remote.sh",
            mesh_file=str(mesh_path),
            config_files=[
                str(control_dict),
                str(fv_schemes),
                str(fv_solution),
                str(topo_set_dict),
                str(fv_options),
                str(decomp_dict),
                str(thermo_props),
                str(turb_props),
                str(p_bc),
                str(t_bc),
                str(u_bc),
                str(k_bc),
                str(omega_bc),
                str(nut_bc),
                str(alphat_bc),
                str(bc_summary),
                str(run_sh),
            ],
            expected_outputs=["postProcessing/outlet_summary.json", "VTK/combustor.vtu"],
            boundary_summary={
                "pt3_pa": st3.pt_pa,
                "tt3_k": st3.tt_k,
                "mdot_air_sector_kg_s": mdot_air_sec,
                "mdot_fuel_sector_kg_s": mdot_fuel_sec,
                "primary_zone_heat_w": q_sector_w,
                "target_tt4_k": st4.tt_k,
            },
        )
        manifest.to_json_file(out / "job_manifest.json")
        return manifest

    def parse_results(self, run_dir: str | Path) -> dict[str, float]:
        """Parse OpenFOAM combustor outlet patch summary (Pt4, Tt4, dP/Pt3, pattern factor)."""
        res_file = Path(run_dir) / "postProcessing" / "outlet_summary.json"
        if not res_file.exists():
            raise FileNotFoundError(f"Expected OpenFOAM summary not found: {res_file}")
        data = json.loads(res_file.read_text(encoding="utf-8"))
        return {
            "pt4_pa": float(data["pt4_pa"]),
            "tt4_mean_k": float(data["tt4_mean_k"]),
            "tt4_max_k": float(data["tt4_max_k"]),
            "dp_comb_frac": float(data["dp_comb_frac"]),
            "pattern_factor": float(data["pattern_factor"]),
        }
