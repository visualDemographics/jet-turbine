"""Step 1 physics verification gates for 0D Brayton cycle and off-design matching."""

from __future__ import annotations

from pathlib import Path

import pytest

from kj66.cycle import crosscheck_cycle_thermo, solve_design_point, solve_off_design_sweep
from kj66.schemas import EngineSpec, StationID

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml"


@pytest.fixture(scope="module")
def spec() -> EngineSpec:
    return EngineSpec.from_yaml_file(CONFIG_PATH)


@pytest.fixture(scope="module")
def design_cycle(spec: EngineSpec):
    return solve_design_point(spec, run_crosscheck=True)


def test_mass_and_power_conservation(design_cycle) -> None:
    """Mandatory conservation gates: mass < 1e-6, shaft power < 1e-5."""
    assert design_cycle.residuals.max_mass_rel_err < 1e-6
    assert design_cycle.residuals.shaft_power_rel_err < 1e-5


def test_real_gas_thermo_crosscheck(spec: EngineSpec, design_cycle) -> None:
    """Verify pyCycle CEA against independent CoolProp (cold) and Cantera (hot) real-gas models."""
    report = crosscheck_cycle_thermo(spec, design_cycle)
    assert report.st2_cp_rel_err < 0.01
    assert report.st3_cp_rel_err < 0.01
    assert report.comp_dh_rel_err < 0.015
    assert report.st4_cp_rel_err < 0.02
    assert report.st5_cp_rel_err < 0.02
    assert report.turb_dh_rel_err < 0.025


def test_kj66_design_point_plausibility(spec: EngineSpec, design_cycle) -> None:
    """Check 0D cycle outputs fall within realistic physical bounds of the 75 N KJ-66."""
    assert set(design_cycle.stations.keys()) == {0, 2, 3, 4, 5, 8, 9}
    assert 60.0 <= design_cycle.net_thrust_n <= 85.0
    assert 800.0 <= design_cycle.stations[int(StationID.TURB_EXIT)].tt_k <= 920.0
    assert 200.0 <= design_cycle.fuel_flow_ml_min <= 330.0
    assert design_cycle.opr == pytest.approx(spec.opr, rel=1e-4)
    # Choked turbine throat A4_throat should be physically near ~1.0-1.4e-3 m^2 (blueprint ~1.11e-3)
    assert 0.7e-3 <= design_cycle.a4_throat_m2 <= 1.8e-3


def test_off_design_running_line_monotonic(spec: EngineSpec, design_cycle) -> None:
    """Verify off-design sweep (80k-120k RPM) maintains conservation and monotonic thrust/OPR."""
    od = solve_off_design_sweep(spec, design_cycle, rpms=[80000.0, 100000.0, 117000.0, 120000.0])
    assert len(od) == 4
    for r in od:
        assert r.residuals.max_mass_rel_err < 1e-6
        assert r.residuals.shaft_power_rel_err < 1e-5
        # Fixed geometric turbine throat area conserved across off-design
        assert abs(r.a4_throat_m2 - design_cycle.a4_throat_m2) / design_cycle.a4_throat_m2 < 0.02

    thrusts = [r.net_thrust_n for r in od]
    oprs = [r.opr for r in od]
    assert thrusts == sorted(thrusts)
    assert oprs == sorted(oprs)
    # Verify 100,000 RPM point is in the neighborhood of experimental 52 N / OPR 1.88
    assert 35.0 <= od[1].net_thrust_n <= 65.0
    assert 1.70 <= od[1].opr <= 2.05
