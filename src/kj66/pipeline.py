"""End-to-end coupled KJ-66 micro-turbojet modeling pipeline orchestrator (Steps 1-6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adapters import (
    CalculiXHotSectionAdapter,
    ElmerThermoModalAdapter,
    OpenFOAMCombustorAdapter,
    SU2TurbomachineryAdapter,
)
from kj66.cad import export_all_cad
from kj66.combustor import screen_combustor
from kj66.cycle import plot_cycle_sweeps, run_parametric_sweeps, solve_design_point
from kj66.meanline import (
    build_combustor_geometry,
    build_flowpath_geometry,
    run_mechanical_screen,
    size_axial_turbine,
    size_centrifugal_compressor,
)
from kj66.mesh import build_parablade_config, mesh_step_file
from kj66.rotordynamics import analyze_rotordynamics, plot_campbell_diagram
from kj66.schemas import EngineSpec


def run_pipeline(
    config_path: str | Path = "configs/kj66_75n.yaml",
    artifacts_dir: str | Path = "artifacts",
    run_sweeps: bool = True,
) -> dict[str, Any]:
    """Execute the full coupled KJ-66 aero-thermo-mechanical pipeline and persist artifacts."""
    art = Path(artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)

    # Step 0: Canonical EngineSpec
    spec = EngineSpec.from_yaml_file(config_path)
    spec.to_json_file(art / "engine_spec.json")

    # Step 1: 0D Brayton cycle & off-design spool matching
    cycle_des = solve_design_point(spec, run_crosscheck=True)
    cycle_des.to_json_file(art / "cycle_design.json")
    sweep_plot_path = None
    if run_sweeps:
        sweeps = run_parametric_sweeps(spec, cycle_des)
        (art / "cycle").mkdir(parents=True, exist_ok=True)
        (art / "cycle" / "sweeps.json").write_text(json.dumps(sweeps, indent=2), encoding="utf-8")
        sweep_plot_path = str(plot_cycle_sweeps(sweeps, art / "cycle"))

    # Step 2: 1D Meanline sizing (centrifugal compressor + axial turbine) & mechanical screen
    comp_geom, comp_maps = size_centrifugal_compressor(spec, cycle_des)
    turb_geom = size_axial_turbine(spec, cycle_des)
    mech = run_mechanical_screen(spec, comp_geom, turb_geom)
    comp_maps.to_json_file(art / "component_maps_1d.json")

    # Step 3: Cantera 0D/1D combustor screening
    comb_geom_init = build_combustor_geometry(spec)
    comb_res = screen_combustor(spec, cycle_des, comb_geom_init)
    comb_res.to_json_file(art / "combustor_screening.json")

    # Couple Step 3 primary/dilution air split back into canonical FlowpathGeometry
    flowpath = build_flowpath_geometry(
        spec,
        comp_geom,
        turb_geom,
        primary_air_frac=comb_res.primary_air_frac,
        dilution_air_frac=comb_res.dilution_air_frac,
    )
    flowpath.to_json_file(art / "flowpath_geometry.json")

    # Step 4: ROSS rotordynamics + Campbell diagram
    rotor_res = analyze_rotordynamics(spec, mech)
    mech.rotordynamics = rotor_res
    mech.to_json_file(art / "mechanical_envelope.json")
    campbell_plot_path = str(plot_campbell_diagram(rotor_res, art / "rotordynamics"))

    # Step 5: Parametric build123d 0.15.0 CAD + Gmsh 5.0.0 SI-meter meshing + ParaBlade hook
    cad_manifest = export_all_cad(flowpath, art / "cad")
    fluid_impeller_mesh = mesh_step_file(
        "fluid_impeller_60deg",
        cad_manifest.parts["fluid_impeller_60deg"].step_path,
        art / "mesh",
        lc_min_mm=0.45,
        lc_max_mm=1.2,
        scale_to_meters=True,
        boundary_mode="radial_fluid_sector",
        sector_angle_deg=60.0,
        tag_shroud=True,
        export_su2=True,
    )
    fluid_turb_mesh = mesh_step_file(
        "fluid_turbine_rotor",
        cad_manifest.parts["fluid_turbine_rotor"].step_path,
        art / "mesh",
        lc_min_mm=0.30,
        lc_max_mm=0.80,
        scale_to_meters=True,
        boundary_mode="fluid_sector",
        sector_angle_deg=360.0 / flowpath.turbine.z_rotor,
        tag_shroud=True,
        export_su2=True,
    )
    fluid_comb_mesh = mesh_step_file(
        "fluid_combustor_60deg",
        cad_manifest.parts["fluid_combustor_60deg"].step_path,
        art / "mesh",
        lc_min_mm=1.2,
        lc_max_mm=4.5,
        scale_to_meters=True,
        boundary_mode="fluid_sector",
        sector_angle_deg=60.0,
        export_msh_v2=True,
    )
    shaft_mesh = mesh_step_file(
        "shaft",
        cad_manifest.parts["shaft"].step_path,
        art / "mesh",
        lc_min_mm=1.5,
        lc_max_mm=4.0,
        scale_to_meters=True,
        export_msh_v2=True,
    )
    turbine_wheel_mesh = mesh_step_file(
        "turbine_wheel",
        cad_manifest.parts["turbine_wheel"].step_path,
        art / "mesh",
        lc_min_mm=0.6,
        lc_max_mm=2.0,
        scale_to_meters=True,
        boundary_mode="turbine_sector",
        export_inp=True,
    )
    fluid_impeller_mesh.to_json_file(art / "mesh" / "fluid_impeller_quality.json")
    fluid_turb_mesh.to_json_file(art / "mesh" / "fluid_turbine_quality.json")
    fluid_comb_mesh.to_json_file(art / "mesh" / "fluid_combustor_quality.json")
    shaft_mesh.to_json_file(art / "mesh" / "shaft_quality.json")
    turbine_wheel_mesh.to_json_file(art / "mesh" / "turbine_wheel_quality.json")

    pb_rotor = build_parablade_config(flowpath, row="turbine_rotor").write_cfg(
        art / "mesh" / "parablade_turbine_rotor.cfg"
    )
    pb_ngv = build_parablade_config(flowpath, row="turbine_ngv").write_cfg(
        art / "mesh" / "parablade_turbine_ngv.cfg"
    )

    # Step 6: Phase 2 Remote Linux/Docker 3D solver adapter decks (real bladed/combustor/360-wheel SI meshes)
    su2_m = SU2TurbomachineryAdapter().prepare_case(
        spec,
        cycle_des,
        flowpath,
        fluid_impeller_mesh.su2_path or fluid_impeller_mesh.msh_path,
        art / "phase2_decks" / "su2",
        turbine_mesh_path=fluid_turb_mesh.su2_path or fluid_turb_mesh.msh_path,
    )
    of_m = OpenFOAMCombustorAdapter().prepare_case(
        spec, cycle_des, flowpath, fluid_comb_mesh.msh_v2_path or fluid_comb_mesh.msh_path, art / "phase2_decks" / "openfoam"
    )
    ccx_m = CalculiXHotSectionAdapter().prepare_case(
        spec, cycle_des, flowpath, turbine_wheel_mesh.inp_path or turbine_wheel_mesh.msh_path, art / "phase2_decks" / "calculix"
    )
    elmer_m = ElmerThermoModalAdapter().prepare_case(
        spec, cycle_des, flowpath, shaft_mesh.msh_v2_path or shaft_mesh.msh_path, art / "phase2_decks" / "elmer"
    )
    fluid_mesh = fluid_impeller_mesh

    summary = {
        "engine_name": spec.engine_name,
        "design_rpm": spec.design_rpm,
        "net_thrust_n": cycle_des.net_thrust_n,
        "egt_k": cycle_des.stations[5].tt_k,
        "fuel_flow_ml_min": cycle_des.fuel_flow_ml_min,
        "a4_throat_cycle_mm2": cycle_des.a4_throat_m2 * 1e6,
        "a4_throat_geom_mm2": turb_geom.a4_throat_geom_m2 * 1e6,
        "mass_conservation_rel_err": cycle_des.residuals.max_mass_rel_err,
        "shaft_power_rel_err": cycle_des.residuals.shaft_power_rel_err,
        "impeller_tip_speed_m_s": mech.impeller_tip_speed_m_s,
        "turbine_root_stress_mpa": mech.blade_root_centrifugal_stress_pa / 1e6,
        "turbine_root_safety_factor": mech.blade_root_safety_factor,
        "combustor_t_mix_k": comb_res.t_mix_exit_k,
        "combustor_est_dp_frac": comb_res.estimated_dp_frac,
        "rotordynamics_margin_pct": rotor_res.separation_margin_pct,
        "cad_parts_exported": list(cad_manifest.parts.keys()),
        "fluid_mesh_tets": fluid_mesh.num_tets,
        "fluid_mesh_min_sicn": fluid_mesh.min_sicn,
        "parablade_configs": [str(pb_rotor), str(pb_ngv)],
        "plots": {"cycle_sweeps": sweep_plot_path, "campbell": campbell_plot_path},
        "phase2_manifests": {
            "su2": su2_m.case_name,
            "openfoam": of_m.case_name,
            "calculix": ccx_m.case_name,
            "elmer": elmer_m.case_name,
        },
    }
    (art / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_pipeline()
    print(json.dumps(out, indent=2))
