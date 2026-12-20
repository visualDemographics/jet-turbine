"""ParaBlade blade-surface parameterization hook driven by FlowpathGeometry.turbine.

Note: ParaBlade is intentionally kept optional (not installed locally in Phase 1/1.5)
and this hook emits a ready-to-run ParaBlade .cfg dictionary for Step 5+ airfoil optimization.
"""

from __future__ import annotations

from pathlib import Path

from kj66.schemas import FlowpathGeometry, StrictModel


class ParaBladeConfig(StrictModel):
    """Structured ParaBlade blade-generation configuration for the KJ-66 axial turbine."""

    row_name: str
    cascade_type: str
    n_blades: int
    r_hub_m: float
    r_tip_m: float
    axial_chord_m: float
    metal_inlet_angle_deg: float
    metal_outlet_angle_deg: float
    stagger_angle_deg: float
    leading_edge_radius_m: float
    trailing_edge_radius_m: float

    def write_cfg(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"% ParaBlade configuration generated from KJ-66 FlowpathGeometry ({self.row_name})",
            f"CASCADE_TYPE = {self.cascade_type}",
            f"N_BLADES = {self.n_blades}",
            f"R_HUB = {self.r_hub_m:.6f}",
            f"R_TIP = {self.r_tip_m:.6f}",
            f"CHORD = {self.axial_chord_m:.6f}",
            f"THETA_IN = {self.metal_inlet_angle_deg:.3f}",
            f"THETA_OUT = {self.metal_outlet_angle_deg:.3f}",
            f"STAGGER = {self.stagger_angle_deg:.3f}",
            f"R_LE = {self.leading_edge_radius_m:.6f}",
            f"R_TE = {self.trailing_edge_radius_m:.6f}",
        ]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def build_parablade_config(geom: FlowpathGeometry, row: str = "turbine_rotor") -> ParaBladeConfig:
    """Derive a ParaBlade airfoil parameterization config directly from Step 2 TurbineGeometry."""
    t = geom.turbine
    if row == "turbine_ngv":
        return ParaBladeConfig(
            row_name="kj66_ngv",
            cascade_type="AXIAL",
            n_blades=t.z_ngv,
            r_hub_m=t.r_hub_m,
            r_tip_m=t.r_tip_m,
            axial_chord_m=0.010,  # Blatt L: 10 mm NGV axial projection
            metal_inlet_angle_deg=0.0,
            metal_outlet_angle_deg=t.alpha4_deg,
            stagger_angle_deg=45.0,
            leading_edge_radius_m=0.00035,
            trailing_edge_radius_m=0.00020,
        )
    stagger = 0.5 * (t.beta4_deg + t.beta5_deg)
    return ParaBladeConfig(
        row_name="kj66_turbine_rotor",
        cascade_type="AXIAL",
        n_blades=t.z_rotor,
        r_hub_m=t.r_hub_m,
        r_tip_m=t.r_tip_m,
        axial_chord_m=t.blade_chord_m,
        metal_inlet_angle_deg=t.beta4_deg,
        metal_outlet_angle_deg=t.beta5_deg,
        stagger_angle_deg=stagger,
        leading_edge_radius_m=0.00040,
        trailing_edge_radius_m=0.00025,
    )
