"""CAD validation and STEP export manager for build123d 0.15.0 parts."""

from __future__ import annotations

from pathlib import Path

import build123d as bd
from pydantic import Field

from kj66.schemas import FlowpathGeometry, StrictModel

from .components import (
    build_casing_and_shroud,
    build_centrifugal_impeller,
    build_combustor_liner,
    build_diffuser,
    build_exhaust_nozzle,
    build_fluid_domain_sector,
    build_shaft,
    build_shaft_tunnel,
    build_turbine_ngv,
    build_turbine_wheel,
    build_turbine_wheel_sector,
)
from .fluid_domains import (
    build_fluid_combustor_sector,
    build_fluid_impeller_sector,
    build_fluid_ngv_sector,
    build_fluid_turbine_rotor_sector,
)


class CADPartRecord(StrictModel):
    """Validation and export metadata for a single generated CAD solid."""

    name: str
    step_path: str
    is_valid: bool
    num_solids: int
    volume_mm3: float = Field(..., gt=0.0)
    bbox_x_mm: float = Field(..., gt=0.0)
    bbox_y_mm: float = Field(..., gt=0.0)
    bbox_z_mm: float = Field(..., gt=0.0)


class CADManifest(StrictModel):
    """Collection of all validated STEP parts exported for a KJ-66 geometry."""

    parts: dict[str, CADPartRecord]


def validate_and_export_part(name: str, part: bd.Part, out_dir: Path) -> CADPartRecord:
    """Enforce mandatory build123d geometry gates (is_valid, solids()==1) and export STEP (mm)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    solids = part.solids()
    if not part.is_valid:
        raise ValueError(f"CAD part '{name}' failed OpenCASCADE validity check (is_valid=False)")
    if len(solids) != 1:
        raise ValueError(f"CAD part '{name}' must contain exactly 1 solid, got {len(solids)}")

    bb = part.bounding_box()
    step_path = out_dir / f"{name}.step"
    ok = bd.export_step(part, str(step_path), unit=bd.Unit.MM)
    if not ok or not step_path.exists() or step_path.stat().st_size == 0:
        raise RuntimeError(f"STEP export failed for part '{name}' -> {step_path}")

    return CADPartRecord(
        name=name,
        step_path=str(step_path),
        is_valid=bool(part.is_valid),
        num_solids=len(solids),
        volume_mm3=float(part.volume),
        bbox_x_mm=float(bb.size.X),
        bbox_y_mm=float(bb.size.Y),
        bbox_z_mm=float(bb.size.Z),
    )


def export_all_cad(geom: FlowpathGeometry, out_dir: str | Path) -> CADManifest:
    """Build, validate, and export all KJ-66 CAD solids and bladed/combustor CFD fluid sectors."""
    out = Path(out_dir)

    # Build primary bladed/liner solids once and reuse them for fluid-negative extraction
    impeller = build_centrifugal_impeller(geom)
    liner = build_combustor_liner(geom)
    ngv = build_turbine_ngv(geom)
    wheel = build_turbine_wheel(geom)

    parts_to_export: dict[str, bd.Part] = {
        "shaft": build_shaft(geom),
        "shaft_tunnel": build_shaft_tunnel(geom),
        "casing_shroud": build_casing_and_shroud(geom),
        "centrifugal_impeller": impeller,
        "diffuser": build_diffuser(geom),
        "combustor_liner": liner,
        "turbine_ngv": ngv,
        "turbine_wheel": wheel,
        "exhaust_nozzle": build_exhaust_nozzle(geom),
        "fluid_sector_60deg": build_fluid_domain_sector(geom, sector_angle_deg=60.0),
        "turbine_wheel_sector": build_turbine_wheel_sector(geom),
        "fluid_impeller_60deg": build_fluid_impeller_sector(geom, impeller=impeller),
        "fluid_ngv_24deg": build_fluid_ngv_sector(geom, ngv=ngv),
        "fluid_turbine_rotor": build_fluid_turbine_rotor_sector(geom, wheel=wheel),
        "fluid_combustor_60deg": build_fluid_combustor_sector(geom, liner=liner),
    }
    records: dict[str, CADPartRecord] = {}
    for name, part in parts_to_export.items():
        records[name] = validate_and_export_part(name, part, out)

    manifest = CADManifest(parts=records)
    manifest.to_json_file(out / "cad_manifest.json")
    return manifest
