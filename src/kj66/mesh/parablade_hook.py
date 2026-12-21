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


def generate_parablade_section(
    chord_mm: float,
    beta_in_deg: float,
    beta_out_deg: float,
    thickness_mm: float,
    n_pts: int = 37,
    stagger_deg: float | None = None,
    dist_in: float = 0.35,
    dist_out: float = 0.35,
) -> list[tuple[float, float]] | None:
    """Generate smooth ParaBlade 2D airfoil coordinates (y_pitch_mm, z_axial_mm) centered at (0, 0).

    Returns None if ParaBlade is not installed so callers can fall back cleanly.
    """
    try:
        import numpy as np
        from parablade.blade_2D_camber_thickness import Blade2DCamberThickness
    except ImportError:
        return None

    t_ratio = max(0.06, min(0.28, thickness_mm / max(1.0, chord_mm)))
    scale = t_ratio / 0.18
    stagger = stagger_deg if stagger_deg is not None else 0.5 * (beta_in_deg + beta_out_deg)
    sv = {
        "stagger": np.array([stagger]),
        "theta_in": np.array([beta_in_deg]),
        "theta_out": np.array([beta_out_deg]),
        "radius_in": np.array([0.055 * scale]),
        "radius_out": np.array([0.030 * scale]),
        "dist_in": np.array([dist_in]),
        "dist_out": np.array([dist_out]),
        "thickness_upper_1": np.array([0.085 * scale]),
        "thickness_upper_2": np.array([0.105 * scale]),
        "thickness_upper_3": np.array([0.095 * scale]),
        "thickness_upper_4": np.array([0.075 * scale]),
        "thickness_upper_5": np.array([0.052 * scale]),
        "thickness_upper_6": np.array([0.032 * scale]),
        "thickness_lower_1": np.array([0.068 * scale]),
        "thickness_lower_2": np.array([0.078 * scale]),
        "thickness_lower_3": np.array([0.068 * scale]),
        "thickness_lower_4": np.array([0.052 * scale]),
        "thickness_lower_5": np.array([0.038 * scale]),
        "thickness_lower_6": np.array([0.028 * scale]),
    }
    blade = Blade2DCamberThickness(sv)
    # Sample u in [0, 1) excluding duplicate endpoint so Polyline(close=True) is watertight
    u = np.linspace(0.0, 1.0, n_pts, endpoint=False)
    coords = np.real(blade.get_section_coordinates(u=u))
    x_ax = coords[0] * chord_mm
    y_pi = coords[1] * chord_mm
    x_ax = x_ax - 0.5 * (float(np.min(x_ax)) + float(np.max(x_ax)))
    y_pi = y_pi - 0.5 * (float(np.min(y_pi)) + float(np.max(y_pi)))
    return [(float(yp), float(za)) for yp, za in zip(y_pi, x_ax)]
