"""Step 4 rotordynamics verification gates (ROSS critical speeds & Campbell margin)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kj66.cycle import solve_design_point
from kj66.meanline import run_mechanical_screen, size_axial_turbine, size_centrifugal_compressor
from kj66.rotordynamics import analyze_rotordynamics, plot_campbell_diagram
from kj66.schemas import EngineSpec

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "kj66_75n.yaml"


@pytest.fixture(scope="module")
def rotor_result():
    spec = EngineSpec.from_yaml_file(CONFIG_PATH)
    cycle = solve_design_point(spec, run_crosscheck=False)
    comp, _ = size_centrifugal_compressor(spec, cycle)
    turb = size_axial_turbine(spec, cycle)
    mech = run_mechanical_screen(spec, comp, turb)
    res = analyze_rotordynamics(spec, mech)
    return spec, mech, res


def test_critical_speeds_and_gyroscopic_splitting(rotor_result) -> None:
    _, _, res = rotor_result
    assert len(res.forward_critical_speeds_rpm) >= 2
    assert len(res.backward_critical_speeds_rpm) >= 2
    # Gyroscopic stiffening splits forward vs backward whirl speeds
    assert res.forward_critical_speeds_rpm[0] != pytest.approx(res.backward_critical_speeds_rpm[0], rel=1e-3)
    # Campbell array well-formed with positive frequencies
    freqs = np.array(res.campbell_forward_freqs_hz)
    assert freqs.shape == (31, 6)
    assert np.all(freqs > 0.0)


def test_design_speed_separation_margin(rotor_result, tmp_path: Path) -> None:
    spec, _, res = rotor_result
    assert res.nearest_critical_rpm is not None
    assert res.separation_margin_pct >= spec.materials.min_critical_speed_margin_pct
    assert res.meets_margin_requirement is True
    # Verify bearing stiffness sweep monotonically raises first critical speed
    c1 = [d["first_fwd_crit_rpm"] for d in res.stiffness_sweep_summary]
    assert c1[-1] > c1[0]
    plot_path = plot_campbell_diagram(res, tmp_path)
    assert plot_path.exists() and plot_path.stat().st_size > 5000
