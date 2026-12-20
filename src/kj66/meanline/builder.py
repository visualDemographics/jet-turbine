"""Assemble complete FlowpathGeometry from EngineSpec + Step 2 meanline + Step 3 combustor split."""

from __future__ import annotations

from kj66.schemas import (
    CombustorGeometry,
    CompressorGeometry,
    EngineSpec,
    FlowpathGeometry,
    LinerHoleRow,
    NozzleAndCasingGeometry,
    TurbineGeometry,
)


def build_combustor_geometry(
    spec: EngineSpec,
    primary_air_frac: float = 0.28,
    dilution_air_frac: float = 0.72,
) -> CombustorGeometry:
    """Build exact KJ-66 annular combustor liner geometry from Blatts E, F, and G."""
    g = spec.geometry
    r_in = 0.5 * g.combustor_inner_liner_id_m
    r_out = 0.5 * g.combustor_outer_liner_id_m
    # Blueprint Blatts E (inner liner part 5.2) & F (outer liner part 5.3) hole patterns
    hole_rows = [
        # Inner liner (Part 5.2, Blatt E): 24x1.5 @11mm, 24x2.0 @18mm, 12x3.5 @36mm, 12x6.0 @46mm
        LinerHoleRow(name="inner_primary_1", wall="inner", axial_pos_m=0.011, count=24, diameter_m=0.0015),
        LinerHoleRow(name="inner_primary_2", wall="inner", axial_pos_m=0.018, count=24, diameter_m=0.0020),
        LinerHoleRow(name="inner_secondary", wall="inner", axial_pos_m=0.036, count=12, diameter_m=0.0035),
        LinerHoleRow(name="inner_dilution", wall="inner", axial_pos_m=0.046, count=12, diameter_m=0.0060),
        # Outer liner (Part 5.3, Blatt F): 24x1.5 @14mm, 12x3.0 @19mm, 24x4.0 @30mm, 12x6.0 @50mm
        LinerHoleRow(name="outer_primary_1", wall="outer", axial_pos_m=0.014, count=24, diameter_m=0.0015),
        LinerHoleRow(name="outer_primary_2", wall="outer", axial_pos_m=0.019, count=12, diameter_m=0.0030),
        LinerHoleRow(name="outer_secondary", wall="outer", axial_pos_m=0.030, count=24, diameter_m=0.0040),
        LinerHoleRow(name="outer_dilution", wall="outer", axial_pos_m=0.050, count=12, diameter_m=0.0060),
    ]
    return CombustorGeometry(
        r_liner_in_m=r_in,
        r_liner_out_m=r_out,
        inner_length_m=g.combustor_inner_length_m,
        outer_length_m=g.combustor_outer_length_m,
        wall_thickness_m=g.combustor_liner_thickness_m,
        n_vaporizer_tubes=g.combustor_vaporizer_tubes,
        vaporizer_od_m=g.combustor_vaporizer_od_m,
        vaporizer_length_m=g.combustor_vaporizer_length_m,
        vaporizer_pitch_r_m=0.5 * 0.081,  # Blatt G: 81 mm pitch circle
        hole_rows=hole_rows,
        primary_air_frac=primary_air_frac,
        dilution_air_frac=dilution_air_frac,
    )


def build_flowpath_geometry(
    spec: EngineSpec,
    comp_geom: CompressorGeometry,
    turb_geom: TurbineGeometry,
    primary_air_frac: float = 0.28,
    dilution_air_frac: float = 0.72,
) -> FlowpathGeometry:
    """Assemble complete canonical FlowpathGeometry for Steps 3, 4, 5, and 6."""
    g = spec.geometry
    comb_geom = build_combustor_geometry(
        spec, primary_air_frac=primary_air_frac, dilution_air_frac=dilution_air_frac
    )
    nozz_casing = NozzleAndCasingGeometry(
        casing_od_m=g.casing_od_m,
        shroud_id_m=g.shroud_id_m,
        overall_length_m=g.overall_length_m,
        nozzle_inlet_r_m=0.5 * g.nozzle_inlet_d_m,
        nozzle_exit_r_m=0.5 * g.nozzle_exit_d_m,
        nozzle_length_m=g.nozzle_length_m,
        exhaust_cone_base_r_m=0.5 * g.exhaust_cone_base_d_m,
        exhaust_cone_tip_r_m=0.5 * g.exhaust_cone_tip_d_m,
        exhaust_cone_length_m=g.exhaust_cone_length_m,
        shaft_total_length_m=g.shaft_total_length_m,
        shaft_bearing_span_m=g.shaft_bearing_span_m,
        shaft_center_od_m=g.shaft_center_od_m,
        shaft_journal_od_m=g.shaft_bearing_journal_d_m,
        shaft_front_overhang_m=g.shaft_front_overhang_m,
        shaft_rear_overhang_m=g.shaft_rear_overhang_m,
        shaft_tunnel_length_m=g.shaft_tunnel_length_m,
        shaft_tunnel_od_m=g.shaft_tunnel_od_m,
        bearing_od_m=g.bearing_od_m,
        bearing_width_m=g.bearing_width_m,
    )
    return FlowpathGeometry(
        compressor=comp_geom,
        combustor=comb_geom,
        turbine=turb_geom,
        nozzle_casing=nozz_casing,
    )
