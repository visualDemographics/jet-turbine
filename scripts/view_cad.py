"""Launch the full assembled 3D KJ-66 micro-turbojet CAD in ocp-viewer.

Usage:
  1. In Terminal 1: .venv/bin/ocp-viewer
  2. Open http://127.0.0.1:3939/viewer in your browser
  3. In Terminal 2: .venv/bin/python scripts/view_cad.py
"""

from __future__ import annotations

from pathlib import Path

import build123d as bd
from ocp_viewer import show

CAD_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "cad"


def main() -> None:
    if not (CAD_DIR / "turbine_wheel.step").exists():
        raise FileNotFoundError(
            "CAD STEP files not found. Run '.venv/bin/python -m kj66.pipeline' first."
        )

    casing = bd.import_step(str(CAD_DIR / "casing_shroud.step"))
    shaft = bd.Pos(0, 0, 12.0) * bd.import_step(str(CAD_DIR / "shaft.step"))
    impeller = bd.Pos(0, 0, 17.0) * bd.import_step(str(CAD_DIR / "centrifugal_impeller.step"))
    diffuser = bd.Pos(0, 0, 42.0) * bd.import_step(str(CAD_DIR / "diffuser.step"))
    tunnel = bd.Pos(0, 0, 52.5) * bd.import_step(str(CAD_DIR / "shaft_tunnel.step"))
    liner = bd.Pos(0, 0, 64.0) * bd.import_step(str(CAD_DIR / "combustor_liner.step"))
    ngv = bd.Pos(0, 0, 140.0) * bd.import_step(str(CAD_DIR / "turbine_ngv.step"))
    wheel = bd.Pos(0, 0, 156.0) * bd.import_step(str(CAD_DIR / "turbine_wheel.step"))
    nozzle = bd.Pos(0, 0, 165.0) * bd.import_step(str(CAD_DIR / "exhaust_nozzle.step"))

    show(
        casing,
        shaft,
        impeller,
        diffuser,
        tunnel,
        liner,
        ngv,
        wheel,
        nozzle,
        names=[
            "casing_shroud",
            "shaft",
            "centrifugal_impeller_6+6",
            "diffuser_15w_36d",
            "shaft_tunnel",
            "combustor_liner",
            "turbine_ngv_15",
            "turbine_wheel_23",
            "exhaust_nozzle",
        ],
        colors=[
            "#9aa5b1",
            "#4a5568",
            "#3182ce",
            "#2b6cb0",
            "#63b3ed",
            "#ed8936",
            "#dd6b20",
            "#d69e2e",
            "#e53e3e",
        ],
        alphas=[0.28, 1.0, 1.0, 0.90, 0.85, 0.95, 0.95, 1.0, 0.85],
    )
    print("Sent full 9-component KJ-66 3D assembly to ocp-viewer (http://127.0.0.1:3939/viewer).")


if __name__ == "__main__":
    main()
