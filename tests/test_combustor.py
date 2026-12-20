"""Step 3 verification gates for Cantera 0D/1D annular combustor screening."""

from __future__ import annotations

from pathlib import Path

import pytest

from kj66.combustor import screen_combustor
from kj66.cycle import solve_design_point
from kj66.meanline import build_combustor_geometry
from kj66.schemas import EngineSpec

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml"


@pytest.fixture(scope="module")
def combustor_res():
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    cycle = solve_design_point(spec, run_crosscheck=False)
    comb_geom = build_combustor_geometry(spec)
    return spec, cycle, screen_combustor(spec, cycle, comb_geom)


def test_combustor_energy_and_stoichiometry(combustor_res) -> None:
    _, _, res = combustor_res
    assert res.energy_balance_rel_err < 1e-5
    assert 0.060 <= res.far_stoich <= 0.072  # n-dodecane ~ 0.0669
    assert 0.18 <= res.phi_global <= 0.35
    assert 0.85 <= res.phi_primary <= 1.15
    assert res.primary_air_frac + res.dilution_air_frac == pytest.approx(1.0, abs=1e-12)


def test_combustor_temperatures_and_pressure_loss(combustor_res) -> None:
    _, cycle, res = combustor_res
    assert 2000.0 <= res.t_ad_primary_k <= 2550.0
    # Cantera n-dodecane mixed exit T should match pyCycle Jet-A Tt4 closely (< 25 K)
    assert abs(res.t_mix_exit_k - cycle.stations[4].tt_k) < 25.0
    # Realistic KJ-66 micro-combustor residence time (~0.5 to 6 ms)
    assert 0.3e-3 <= res.psr_residence_time_s <= 8.0e-3
    # Realistic liner pressure drop budget (2% - 10%)
    assert 0.02 <= res.estimated_dp_frac <= 0.10
    assert "co2" in {k.lower() for k in res.exit_mole_fractions}
    assert "h2o" in {k.lower() for k in res.exit_mole_fractions}
