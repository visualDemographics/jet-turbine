"""Schema validation, SI bounds, and JSON/YAML round-trip verification."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from kj66.schemas import (
    ComponentMaps,
    EngineSpec,
    GeometryAnchors,
    SpeedLine,
    StationID,
    StationState,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "kj66_75n.yaml"


def test_load_canonical_kj66_yaml() -> None:
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    assert spec.engine_name == "KJ-66-75N"
    assert spec.design_rpm == pytest.approx(117000.0)
    assert spec.ambient.p0_pa == pytest.approx(101325.0)
    assert spec.ambient.t0_k == pytest.approx(288.15)
    assert spec.geometry.impeller_tip_d_m == pytest.approx(0.066)
    assert spec.geometry.impeller_main_blades == 6
    assert spec.geometry.impeller_splitter_blades == 6
    assert spec.geometry.diffuser_vanes == 15
    assert spec.geometry.combustor_vaporizer_tubes == 6
    assert spec.geometry.ngv_vanes == 15
    assert spec.geometry.turbine_blades == 23


def test_schema_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        EngineSpec(unknown_field=123)  # type: ignore[call-arg]


def test_geometry_radial_order_validator() -> None:
    with pytest.raises(ValidationError):
        GeometryAnchors(impeller_inlet_shroud_d_m=0.070, impeller_tip_d_m=0.066)


def test_json_yaml_round_trip(tmp_path: Path) -> None:
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    jpath = spec.to_json_file(tmp_path / "spec.json")
    ypath = spec.to_yaml_file(tmp_path / "spec.yaml")

    assert EngineSpec.from_json_file(jpath) == spec
    assert EngineSpec.from_yaml_file(ypath) == spec

    st = StationState(
        station_id=StationID.AMBIENT,
        name="ambient",
        pt_pa=101325.0,
        tt_k=288.15,
        ps_pa=101325.0,
        ts_k=288.15,
        mdot_kg_s=0.22,
        mach=0.0,
        area_m2=0.0015,
        velocity_m_s=0.0,
        rho_kg_m3=1.225,
        cp_j_per_kg_k=1004.5,
        gamma=1.4,
        far=0.0,
        composition={"N2": 0.78, "O2": 0.21, "Ar": 0.01},
    )
    st_path = st.to_json_file(tmp_path / "st0.json")
    assert StationState.from_json_file(st_path) == st

    maps = ComponentMaps(
        source="1d_meanline",
        compressor_lines=[
            SpeedLine(nc_frac=1.0, rpm=117000.0, mdot_corr_kg_s=[0.20, 0.22], pr=[2.25, 2.20], eta_is=[0.74, 0.75])
        ],
    )
    m_path = maps.to_json_file(tmp_path / "maps.json")
    assert ComponentMaps.from_json_file(m_path) == maps
