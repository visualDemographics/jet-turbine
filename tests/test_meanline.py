"""Step 2 aerodynamic and mechanical verification gates (1D meanline + AN^2 screen)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kj66.cycle import solve_design_point
from kj66.meanline import (
    build_flowpath_geometry,
    run_mechanical_screen,
    size_axial_turbine,
    size_centrifugal_compressor,
)
from kj66.schemas import EngineSpec

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml"


@pytest.fixture(scope="module")
def meanline_bundle():
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    cycle = solve_design_point(spec, run_crosscheck=False)
    comp, maps = size_centrifugal_compressor(spec, cycle)
    turb = size_axial_turbine(spec, cycle)
    mech = run_mechanical_screen(spec, comp, turb)
    geom = build_flowpath_geometry(spec, comp, turb)
    return spec, cycle, comp, maps, turb, mech, geom


def test_centrifugal_compressor_aero_bounds(meanline_bundle) -> None:
    spec, _, comp, maps, _, _, _ = meanline_bundle
    # U2 = omega * r2 = 117000 * 2pi/60 * 0.033 = 404.32 m/s
    assert comp.u2_tip_m_s == pytest.approx(404.32, rel=1e-3)
    assert comp.u2_tip_m_s < spec.materials.max_impeller_tip_speed_m_s
    assert 0.80 <= comp.slip_factor <= 0.92
    assert 0.40 <= comp.m1_rel_tip <= 0.95
    assert 0.003 <= comp.b2_exit_m <= 0.009  # physical impeller exit width vs 6.5 mm diffuser
    assert 0.45 <= comp.diffuser_cp_recovery <= 0.72
    assert 1.9 <= comp.stage_pr_predicted <= 2.6
    assert 0.68 <= comp.stage_eta_is_predicted <= 0.84
    assert len(maps.compressor_lines) == 6


def test_axial_turbine_aero_bounds(meanline_bundle) -> None:
    _, cycle, _, _, turb, _, _ = meanline_bundle
    assert 0.10 <= turb.reaction <= 0.65
    # Classic KJ-66 23-blade 6.5 mm chord wheel is moderately high-loaded (Zw ~ 1.2-1.4)
    assert 0.65 <= turb.zweifel_coeff <= 1.45
    assert turb.exit_swirl_deg <= 30.0
    assert 0.45 <= turb.m4_abs <= 1.05
    # Geometric NGV exit area must be larger than choked A4* (subsonic/transonic NGV)
    assert turb.a4_throat_geom_m2 >= cycle.a4_throat_m2 * 0.95
    assert turb.a4_throat_geom_m2 <= cycle.a4_throat_m2 * 1.45
    assert 0.72 <= turb.stage_eta_is_predicted <= 0.88


def test_mechanical_screen_117k_rpm(meanline_bundle) -> None:
    spec, _, _, _, _, mech, geom = meanline_bundle
    assert mech.impeller_tip_speed_margin_pct > 10.0
    assert mech.turbine_an2_m2_rpm2 < spec.materials.max_turbine_an2_m2_rpm2
    assert mech.blade_root_centrifugal_stress_pa < spec.materials.turbine_allowable_root_stress_pa
    assert mech.blade_root_safety_factor > 1.25
    # Sanity check on realistic KJ-66 rotating hardware masses
    assert 0.03 <= mech.impeller_mass_kg <= 0.15
    assert 0.05 <= mech.turbine_mass_kg <= 0.25
    assert 0.06 <= mech.shaft_mass_kg <= 0.25
    assert geom.compressor.z_main == 6
    assert geom.compressor.z_splitter == 6
