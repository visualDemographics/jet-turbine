"""Step 6 verification gates for Phase 2 remote solver adapters and full pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters import (
    CalculiXHotSectionAdapter,
    ElmerThermoModalAdapter,
    OpenFOAMCombustorAdapter,
    SU2TurbomachineryAdapter,
)
from kj66.cycle import solve_design_point
from kj66.meanline import build_flowpath_geometry, size_axial_turbine, size_centrifugal_compressor
from kj66.pipeline import run_pipeline
from kj66.schemas import ComponentMaps, EngineSpec

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml"


def test_phase2_adapters_dry_run_and_parsers(tmp_path: Path) -> None:
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    cycle = solve_design_point(spec, run_crosscheck=False)
    comp, _ = size_centrifugal_compressor(spec, cycle)
    turb = size_axial_turbine(spec, cycle)
    geom = build_flowpath_geometry(spec, comp, turb)

    fake_su2_mesh = tmp_path / "fluid_sector.su2"
    fake_msh = tmp_path / "fluid_sector.msh"
    fake_su2_mesh.write_text("NDIME= 3\n", encoding="utf-8")
    fake_msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")

    # 1. SU2 adapter deck + mock speedline CSV -> ComponentMaps round-trip
    su2_dir = tmp_path / "su2"
    su2 = SU2TurbomachineryAdapter()
    su2_manifest = su2.prepare_case(spec, cycle, geom, fake_su2_mesh, su2_dir)
    assert su2_manifest.solver == "SU2"
    for cfg in su2_manifest.config_files:
        assert Path(cfg).exists()
    (su2_dir / "su2_speedlines.csv").write_text(
        "component,rpm,nc_frac,mdot_corr_kg_s,pr,eta_is\n"
        "compressor,117000,1.0,0.20,2.24,0.74\n"
        "compressor,117000,1.0,0.22,2.20,0.75\n"
        "turbine,117000,1.0,0.22,1.61,0.80\n",
        encoding="utf-8",
    )
    maps = su2.parse_results(su2_dir)
    assert isinstance(maps, ComponentMaps)
    assert maps.source == "su2_cfd"
    assert len(maps.compressor_lines) == 1
    assert len(maps.turbine_lines) == 1

    # 2. OpenFOAM combustor adapter deck + mock summary parser
    of_dir = tmp_path / "openfoam"
    of = OpenFOAMCombustorAdapter()
    of_manifest = of.prepare_case(spec, cycle, geom, fake_msh, of_dir)
    assert of_manifest.solver == "OpenFOAM"
    (of_dir / "postProcessing").mkdir(parents=True, exist_ok=True)
    (of_dir / "postProcessing" / "outlet_summary.json").write_text(
        json.dumps({"pt4_pa": 208000.0, "tt4_mean_k": 970.0, "tt4_max_k": 1060.0, "dp_comb_frac": 0.052, "pattern_factor": 0.15}),
        encoding="utf-8",
    )
    of_res = of.parse_results(of_dir)
    assert of_res["tt4_mean_k"] == pytest.approx(970.0)

    # 3. CalculiX hot-section adapter deck + mock parser
    ccx_dir = tmp_path / "calculix"
    ccx = CalculiXHotSectionAdapter()
    ccx_manifest = ccx.prepare_case(spec, cycle, geom, fake_msh, ccx_dir)
    assert ccx_manifest.solver == "CalculiX"
    (ccx_dir / "calculix_summary.json").write_text(
        json.dumps({"max_von_mises_pa": 265e6, "max_radial_growth_m": 0.00012, "min_safety_factor": 1.70}),
        encoding="utf-8",
    )
    ccx_res = ccx.parse_results(ccx_dir)
    assert ccx_res["min_safety_factor"] == pytest.approx(1.70)

    # 4. Elmer FEM adapter deck + mock eigenvalues parser
    elmer_dir = tmp_path / "elmer"
    elmer = ElmerThermoModalAdapter()
    elmer_manifest = elmer.prepare_case(spec, cycle, geom, fake_msh, elmer_dir)
    assert elmer_manifest.solver == "ElmerFEM"
    (elmer_dir / "eigenvalues.dat").write_text("1 1160.0\n2 2380.0\n", encoding="utf-8")
    elmer_res = elmer.parse_results(elmer_dir)
    assert elmer_res["modal_speeds_rpm"] == pytest.approx([69600.0, 142800.0])


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    summary = run_pipeline(config_path=CONFIG_PATH, artifacts_dir=tmp_path / "art", run_sweeps=False)
    assert summary["mass_conservation_rel_err"] < 1e-6
    assert summary["shaft_power_rel_err"] < 1e-5
    assert summary["fluid_mesh_min_sicn"] > 0.05
    assert (tmp_path / "art" / "pipeline_summary.json").exists()
    assert (tmp_path / "art" / "rotordynamics" / "campbell_diagram.png").exists()


def test_gcp_spot_launcher_dry_run_safeguards() -> None:
    import subprocess

    root = Path(__file__).resolve().parents[1]
    env_sh = root / "cloud" / "gcp" / "env.sh"
    launch_sh = root / "cloud" / "gcp" / "launch_run.sh"
    compose_yml = root / "cloud" / "gcp" / "docker-compose.yml"
    assert env_sh.exists() and launch_sh.exists() and compose_yml.exists()

    # Syntax check
    subprocess.run(["bash", "-n", str(env_sh), str(launch_sh)], check=True)

    # Dry-run check across Core Campaign stages (no VM created!)
    for stage, expected_machine, expected_cap in [
        ("run0", "n2-standard-8", "1h"),
        ("run1", "n2-standard-32", "1h"),
        ("run2a", "n2-standard-64", "3h"),
        ("run2b", "n2-standard-64", "3h"),
        ("run3", "n2-standard-64", "3h"),
    ]:
        out = subprocess.run(
            ["bash", str(launch_sh), stage, "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "project-3e0f0056-9440-4604-a15" in out
        assert "europe-west4-a" in out
        assert expected_machine in out
        assert "--provisioning-model=SPOT" in out
        assert "--instance-termination-action=STOP" in out
        assert f"--max-run-duration={expected_cap}" in out
        assert "sudo shutdown -h +" in out
        assert "trap cleanup" in out


def test_su2_physics_gate_and_cycle_calibration(tmp_path: Path) -> None:
    import yaml
    from kj66.cycle.turbojet_cycle import calibrate_spec_from_maps, solve_design_point
    from kj66.schemas import EngineSpec

    csv_file = tmp_path / "su2_speedlines.csv"
    csv_file.write_text(
        "\n".join(
            [
                "tag,component,rpm,nc_frac,mdot_corr_kg_s,mass_rel_err,pr,eta_is",
                "bad_mass,compressor,117000,1.0,0.03,0.11,1.79,0.13",
                "bad_eta,turbine,117000,1.0,0.22,0.005,1.65,1.05",
                "good_c,compressor,117000,1.0,0.215,0.008,2.24,0.742",
                "good_t,turbine,117000,1.0,0.218,0.009,1.68,0.815",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    maps = SU2TurbomachineryAdapter().parse_results(tmp_path, enforce_physics_gate=True)
    assert len(maps.compressor_lines) == 1 and len(maps.turbine_lines) == 1
    assert abs(maps.compressor_lines[0].eta_is[0] - 0.742) < 1e-6
    assert abs(maps.turbine_lines[0].eta_is[0] - 0.815) < 1e-6

    spec = EngineSpec.model_validate(
        yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml").read_text())
    )
    cal_spec = calibrate_spec_from_maps(spec, maps)
    assert abs(cal_spec.components.eta_comp_is - 0.742) < 1e-6
    assert abs(cal_spec.components.eta_turb_is - 0.815) < 1e-6

    cal_res = solve_design_point(cal_spec, run_crosscheck=False)
    assert cal_res.residuals.max_mass_rel_err < 1e-6
    assert cal_res.residuals.shaft_power_rel_err < 1e-5
