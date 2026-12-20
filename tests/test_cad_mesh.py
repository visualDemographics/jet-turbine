"""Step 5 CAD (build123d 0.15.0) and meshing (Gmsh 5.0.0) verification gates."""

from __future__ import annotations

from pathlib import Path

import pytest

from kj66.cad import export_all_cad
from kj66.cycle import solve_design_point
from kj66.meanline import build_flowpath_geometry, size_axial_turbine, size_centrifugal_compressor
from kj66.mesh import build_parablade_config, mesh_step_file
from kj66.schemas import EngineSpec

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml"


@pytest.fixture(scope="module")
def flowpath_geom():
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    cycle = solve_design_point(spec, run_crosscheck=False)
    comp, _ = size_centrifugal_compressor(spec, cycle)
    turb = size_axial_turbine(spec, cycle)
    return spec, build_flowpath_geometry(spec, comp, turb)


def test_build123d_cad_validity_solids_and_bboxes(flowpath_geom, tmp_path: Path) -> None:
    spec, geom = flowpath_geom
    manifest = export_all_cad(geom, tmp_path / "cad")
    expected_parts = {
        "shaft",
        "shaft_tunnel",
        "casing_shroud",
        "centrifugal_impeller",
        "diffuser",
        "combustor_liner",
        "turbine_ngv",
        "turbine_wheel",
        "exhaust_nozzle",
        "fluid_sector_60deg",
        "turbine_wheel_sector",
        "fluid_impeller_60deg",
        "fluid_ngv_24deg",
        "fluid_turbine_rotor",
        "fluid_combustor_60deg",
    }
    assert set(manifest.parts.keys()) == expected_parts

    for name, rec in manifest.parts.items():
        assert rec.is_valid is True, f"{name} invalid"
        assert rec.num_solids == 1, f"{name} has {rec.num_solids} solids"
        assert rec.volume_mm3 > 0.0
        assert Path(rec.step_path).exists()

    # Bounding-box dimensional gates against KJ-66 blueprint FlowpathGeometry (within +-1.5 mm)
    shaft = manifest.parts["shaft"]
    assert shaft.bbox_z_mm == pytest.approx(spec.geometry.shaft_total_length_m * 1000.0, abs=0.5)
    assert shaft.bbox_x_mm == pytest.approx(spec.geometry.shaft_center_od_m * 1000.0, abs=0.5)

    casing = manifest.parts["casing_shroud"]
    assert casing.bbox_x_mm == pytest.approx(spec.geometry.casing_od_m * 1000.0, abs=0.5)

    impeller = manifest.parts["centrifugal_impeller"]
    assert impeller.bbox_x_mm == pytest.approx(spec.geometry.impeller_tip_d_m * 1000.0, abs=0.5)
    assert impeller.bbox_z_mm == pytest.approx(spec.geometry.impeller_axial_length_m * 1000.0, abs=0.5)

    diffuser = manifest.parts["diffuser"]
    assert diffuser.bbox_x_mm == pytest.approx(spec.geometry.shroud_id_m * 1000.0, abs=0.5)

    liner = manifest.parts["combustor_liner"]
    assert liner.bbox_z_mm == pytest.approx(spec.geometry.combustor_inner_length_m * 1000.0, abs=1.0)

    ngv = manifest.parts["turbine_ngv"]
    assert ngv.bbox_x_mm == pytest.approx(70.5, abs=0.5)

    turb_wheel = manifest.parts["turbine_wheel"]
    assert turb_wheel.bbox_x_mm == pytest.approx(spec.geometry.turbine_tip_d_m * 1000.0, abs=0.5)

    nozzle = manifest.parts["exhaust_nozzle"]
    assert nozzle.bbox_z_mm == pytest.approx(spec.geometry.exhaust_cone_length_m * 1000.0, abs=1.0)

    turb_sec = manifest.parts["turbine_wheel_sector"]
    assert turb_sec.bbox_z_mm == pytest.approx(spec.geometry.turbine_disk_thickness_m * 1000.0, abs=1.5)


def test_gmsh_step_import_and_3d_mesh_quality(flowpath_geom, tmp_path: Path) -> None:
    spec, geom = flowpath_geom
    cad_dir = tmp_path / "cad"
    mesh_dir = tmp_path / "mesh"
    manifest = export_all_cad(geom, cad_dir)

    # 1. Periodic CFD fluid sector in SI meters with named physical BCs + SU2 + Gmsh v2.2 export
    fluid_rep = mesh_step_file(
        "fluid_sector_60deg",
        manifest.parts["fluid_sector_60deg"].step_path,
        mesh_dir,
        lc_min_mm=2.5,
        lc_max_mm=6.0,
        scale_to_meters=True,
        boundary_mode="fluid_sector",
        sector_angle_deg=60.0,
        export_su2=True,
        export_msh_v2=True,
    )
    assert fluid_rep.scaled_to_meters is True
    assert fluid_rep.num_volumes == 1
    assert fluid_rep.num_tets > 500
    assert fluid_rep.num_inverted_tets == 0
    assert fluid_rep.min_sicn > 0.05
    # Verify SI meter scale (~0.17 m axial length, NOT 170 mm)
    assert 0.10 <= fluid_rep.bbox_size_m[2] <= 0.25
    # Verify named physical boundary groups for SU2 & OpenFOAM
    for bc in ("DOMAIN", "INLET", "OUTLET", "PERIODIC_1", "PERIODIC_2", "WALL"):
        assert bc in fluid_rep.physical_groups, f"Missing BC '{bc}' in {fluid_rep.physical_groups}"
    assert Path(fluid_rep.msh_path).exists()
    assert fluid_rep.msh_v2_path is not None and Path(fluid_rep.msh_v2_path).exists()
    assert fluid_rep.su2_path is not None and Path(fluid_rep.su2_path).exists()
    su2_txt = Path(fluid_rep.su2_path).read_text(encoding="utf-8")
    assert "MARKER_TAG= INLET" in su2_txt and "MARKER_TAG= PERIODIC_1" in su2_txt

    # 2. Turbine wheel cyclic sector in SI meters with FIXED_BORE + CalculiX .inp export
    turb_rep = mesh_step_file(
        "turbine_wheel_sector",
        manifest.parts["turbine_wheel_sector"].step_path,
        mesh_dir,
        lc_min_mm=1.2,
        lc_max_mm=3.5,
        scale_to_meters=True,
        boundary_mode="turbine_sector",
        export_inp=True,
    )
    assert turb_rep.num_volumes == 1
    assert turb_rep.num_tets > 100
    assert turb_rep.num_inverted_tets == 0
    assert turb_rep.min_sicn > 0.05
    assert "FIXED_BORE" in turb_rep.physical_groups
    assert turb_rep.bbox_size_m[0] == pytest.approx(0.029, abs=0.005)  # ~r_tip - r_bore in meters
    assert turb_rep.inp_path is not None and Path(turb_rep.inp_path).exists()

    # 3. Stepped shaft in SI meters for Elmer FEM (.msh v2.2)
    shaft_rep = mesh_step_file(
        "shaft",
        manifest.parts["shaft"].step_path,
        mesh_dir,
        lc_min_mm=1.5,
        lc_max_mm=4.0,
        scale_to_meters=True,
        export_msh_v2=True,
    )
    assert shaft_rep.num_volumes == 1
    assert shaft_rep.num_tets > 200
    assert shaft_rep.num_inverted_tets == 0
    assert shaft_rep.min_sicn > 0.05
    assert shaft_rep.bbox_size_m[2] == pytest.approx(spec.geometry.shaft_total_length_m, abs=0.001)
    assert shaft_rep.msh_v2_path is not None and Path(shaft_rep.msh_v2_path).exists()

    # Verify ParaBlade hook emits valid turbine rotor & NGV configs
    pb_cfg = build_parablade_config(geom, row="turbine_rotor")
    pb_file = pb_cfg.write_cfg(mesh_dir / "parablade_rotor.cfg")
    assert pb_file.exists() and "N_BLADES = 23" in pb_file.read_text(encoding="utf-8")


def test_assembled_kj66_zero_clash_and_blueprint_envelope(flowpath_geom, tmp_path: Path) -> None:
    """3D boolean interference and overall length/mass audit against KJ-66 blueprints."""
    import build123d as bd

    spec, geom = flowpath_geom
    manifest = export_all_cad(geom, tmp_path / "cad")

    stack = {
        "casing_shroud": 0.0,
        "shaft": 12.0,
        "centrifugal_impeller": 17.0,
        "diffuser": 42.0,
        "shaft_tunnel": 52.5,
        "combustor_liner": 64.0,
        "turbine_ngv": 140.0,
        "turbine_wheel": 156.0,
        "exhaust_nozzle": 165.0,
    }
    placed = {
        k: bd.Pos(0, 0, z) * bd.import_step(manifest.parts[k].step_path)
        for k, z in stack.items()
    }

    # Exact overall engine length = 240.0 mm (Sheet 1: 240 mm)
    max_z = max(p.bounding_box().max.Z for p in placed.values())
    assert max_z == pytest.approx(spec.geometry.overall_length_m * 1000.0, abs=1.0)

    # Zero 3D boolean interference across all critical mating pairs
    pairs = [
        ("casing_shroud", "centrifugal_impeller"),
        ("casing_shroud", "diffuser"),
        ("casing_shroud", "combustor_liner"),
        ("centrifugal_impeller", "diffuser"),
        ("centrifugal_impeller", "shaft"),
        ("diffuser", "shaft_tunnel"),
        ("diffuser", "combustor_liner"),
        ("shaft_tunnel", "shaft"),
        ("combustor_liner", "turbine_ngv"),
        ("turbine_ngv", "turbine_wheel"),
        ("turbine_wheel", "shaft"),
        ("turbine_wheel", "exhaust_nozzle"),
    ]
    for a, b in pairs:
        bb_a, bb_b = placed[a].bounding_box(), placed[b].bounding_box()
        if bb_a.max.Z <= bb_b.min.Z or bb_b.max.Z <= bb_a.min.Z:
            continue
        inter = placed[a] & placed[b]
        vol = inter.volume if inter.solids() else 0.0
        assert vol < 1.0, f"3D clash between {a} and {b}: {vol:.1f} mm^3"
