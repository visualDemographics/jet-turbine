"""Automated Gmsh 5.0.0 STEP import, SI-meter scaling, named BCs, 3D meshing, and quality audit."""

from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np
from pydantic import Field

from kj66.schemas import StrictModel


class MeshQualityReport(StrictModel):
    """Quantitative Gmsh surface/volume mesh quality summary (strictly SI meters when scaled)."""

    part_name: str
    step_path: str
    msh_path: str
    msh_v2_path: str | None = None
    su2_path: str | None = None
    inp_path: str | None = None
    scaled_to_meters: bool = True
    bbox_size_m: list[float] = Field(default_factory=list)
    physical_groups: list[str] = Field(default_factory=list)
    num_volumes: int = Field(..., ge=1)
    num_surfaces: int = Field(..., ge=1)
    num_nodes: int = Field(..., gt=0)
    num_tets: int = Field(..., gt=0)
    min_sicn: float
    mean_sicn: float
    num_inverted_tets: int = Field(..., ge=0)


def _classify_fluid_sector_surfaces(
    surfaces: list[tuple[int, int]],
    z_min: float,
    z_max: float,
    sector_angle_deg: float = 60.0,
    radial_outlet: bool = False,
    tag_shroud: bool = False,
) -> dict[str, list[int]]:
    """Classify periodic fluid-sector faces into INLET, OUTLET, PERIODIC_1, PERIODIC_2, optional SHROUD, WALL."""
    z_tol = max(1e-5, 0.005 * (z_max - z_min))
    ang_rad = math.radians(sector_angle_deg)
    ang_tol = math.radians(2.0)

    # Find max cylindrical radius for radial OUTLET and stationary SHROUD detection
    r_max = 0.0
    for dim, tag in surfaces:
        cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
        r_max = max(r_max, math.hypot(cx, cy))

    groups: dict[str, list[int]] = {
        "INLET": [],
        "OUTLET": [],
        "PERIODIC_1": [],
        "PERIODIC_2": [],
        "WALL": [],
    }
    if tag_shroud:
        groups["SHROUD"] = []

    for dim, tag in surfaces:
        xmin, ymin, zmin_s, xmax, ymax, zmax_s = gmsh.model.occ.getBoundingBox(dim, tag)
        cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)

        # Axial inlet plane (z == z_min)
        if abs(zmin_s - z_min) < z_tol and abs(zmax_s - z_min) < z_tol:
            groups["INLET"].append(tag)
            continue

        # Outlet plane: axial (z == z_max) or radial cylindrical exit (r ~= r_max)
        if radial_outlet:
            r_c = math.hypot(cx, cy)
            if r_max > 0.0 and r_c >= r_max * 0.96 and abs(zmax_s - zmin_s) < 0.45 * (z_max - z_min):
                groups["OUTLET"].append(tag)
                continue
        else:
            if abs(zmin_s - z_max) < z_tol and abs(zmax_s - z_max) < z_tol:
                groups["OUTLET"].append(tag)
                continue

        # Azimuthal periodic planes: theta = 0 (y == 0) and theta = sector_angle_deg
        # Check exact normal alignment + tight plane distance so nearby airfoil facets are never misclassified
        r_c = math.hypot(cx, cy)
        p_tol = max(1e-6, 1e-3 * r_max) if r_max > 0.0 else z_tol
        if r_c > 1e-6:
            b_lo, b_hi = gmsh.model.getParametrizationBounds(dim, tag)
            nx_s, ny_s, nz_s = gmsh.model.getNormal(tag, [0.5 * (b_lo[0] + b_hi[0]), 0.5 * (b_lo[1] + b_hi[1])])
            if abs(ny_s) > 0.999 and abs(cy) < p_tol and cx > 0.0:
                groups["PERIODIC_1"].append(tag)
                continue
            theta_c = math.atan2(cy, cx)
            if theta_c < 0.0:
                theta_c += 2.0 * math.pi
            dist_c = abs(-math.sin(ang_rad) * cx + math.cos(ang_rad) * cy)
            n_align = abs(-math.sin(ang_rad) * nx_s + math.cos(ang_rad) * ny_s)
            if n_align > 0.999 and dist_c < p_tol and abs(theta_c - ang_rad) < ang_tol:
                groups["PERIODIC_2"].append(tag)
                continue

        # Stationary outer shroud casing detection (axisymmetric full-sector outer contour)
        if tag_shroud and r_max > 0.0 and r_c > 1e-6:
            theta_c = math.atan2(cy, cx)
            if theta_c < 0.0:
                theta_c += 2.0 * math.pi
            centered_az = abs(theta_c - 0.5 * ang_rad) < math.radians(1.0)
            if radial_outlet:
                # Forward shroud contour of centrifugal impeller (excludes rear backplate at z ~= z_max)
                if centered_az and r_c > 0.55 * r_max and zmax_s <= z_max - 0.08 * (z_max - z_min):
                    groups["SHROUD"].append(tag)
                    continue
            else:
                # Outer cylindrical shroud of axial turbine rotor
                if centered_az and r_c >= 0.96 * r_max:
                    groups["SHROUD"].append(tag)
                    continue

        groups["WALL"].append(tag)

    return groups


def _sanitize_calculix_inp(inp_path: Path) -> None:
    """Make Gmsh Abaqus .inp pure 3D CalculiX: add NSET=NALL on *NODE and strip 2D CPS3/T3D2 blocks."""
    lines = inp_path.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    skip_block = False
    for line in lines:
        upper = line.strip().upper()
        if upper.startswith("*"):
            if upper == "*NODE":
                skip_block = False
                out_lines.append("*NODE, NSET=NALL")
                continue
            if upper.startswith("*ELEMENT") and ("TYPE=CPS" in upper or "TYPE=T3D" in upper):
                skip_block = True
                continue
            if upper.startswith("*ELSET") and ("SURFACE" in upper or "FREE_WALL" in upper or "FIXED_BORE" in upper):
                skip_block = True
                continue
            skip_block = False
        if not skip_block:
            out_lines.append(line)

    # Extract FIXED_BORE nodes on front axial ring (z <= z_min + 5e-4 m) into BORE_Z0 for axial-free thermal expansion
    node_z: dict[int, float] = {}
    bore_ids: list[int] = []
    mode = ""
    for line in out_lines:
        u = line.strip().upper()
        if u.startswith("*NODE"):
            mode = "NODE"
            continue
        if u.startswith("*NSET") and "FIXED_BORE" in u:
            mode = "BORE"
            continue
        if u.startswith("*"):
            mode = ""
            continue
        if mode == "NODE":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4 and parts[0].isdigit():
                node_z[int(parts[0])] = float(parts[3])
        elif mode == "BORE":
            for tok in line.replace(",", " ").split():
                if tok.isdigit():
                    bore_ids.append(int(tok))
    if bore_ids and node_z:
        z_min = min(node_z[n] for n in bore_ids if n in node_z)
        bore_z0 = [n for n in bore_ids if n in node_z and node_z[n] <= z_min + 5.0e-4]
        if bore_z0:
            out_lines.append("*NSET, NSET=BORE_Z0")
            for k in range(0, len(bore_z0), 10):
                out_lines.append(", ".join(str(n) for n in bore_z0[k : k + 10]))

    inp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _classify_turbine_sector_surfaces(
    surfaces: list[tuple[int, int]],
) -> dict[str, list[int]]:
    """Classify turbine wheel sector faces into FIXED_BORE (inner shaft bore) and FREE_WALL."""
    # Find minimum radial distance among all faces to identify the inner bore cylindrical face
    radii: list[tuple[int, float]] = []
    for dim, tag in surfaces:
        cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
        radii.append((tag, math.hypot(cx, cy)))

    r_min = min(r for _, r in radii)
    groups: dict[str, list[int]] = {"FIXED_BORE": [], "FREE_WALL": []}
    for tag, r_val in radii:
        if r_val <= r_min * 1.15:
            groups["FIXED_BORE"].append(tag)
        else:
            groups["FREE_WALL"].append(tag)
    return groups


def mesh_step_file(
    part_name: str,
    step_path: str | Path,
    out_dir: str | Path,
    lc_min_mm: float = 2.0,
    lc_max_mm: float = 6.0,
    scale_to_meters: bool = True,
    boundary_mode: str = "generic",
    sector_angle_deg: float = 60.0,
    tag_shroud: bool = False,
    wall_refinement: bool = False,
    lc_wall_mm: float = 0.16,
    bl_dist_max_mm: float = 1.5,
    prism_bl: bool = False,
    bl_first_layer_mm: float = 0.02,
    bl_ratio: float = 1.2,
    bl_layers: int = 8,
    element_order: int = 1,
    hole_refine_z_mm: list[tuple[float, float, float, float]] | None = None,
    export_su2: bool = False,
    export_msh_v2: bool = False,
    export_inp: bool = False,
) -> MeshQualityReport:
    """Import a build123d STEP file into Gmsh 5.0.0, scale to SI meters, tag BCs, mesh, and audit."""
    step_file = Path(step_path)
    if not step_file.exists():
        raise FileNotFoundError(f"STEP file not found: {step_file}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    msh_path = out / f"{part_name}.msh"
    msh_v2_path = (out / f"{part_name}_v2.msh") if export_msh_v2 else None
    su2_path = (out / f"{part_name}.su2") if export_su2 else None
    inp_path = (out / f"{part_name}.inp") if export_inp else None

    scale = 1e-3 if scale_to_meters else 1.0
    physical_names: list[str] = []

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCFixDegenerated", 1)
        gmsh.option.setNumber("Geometry.OCCFixSmallEdges", 1)
        gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1)
        gmsh.model.add(part_name)
        gmsh.model.occ.importShapes(str(step_file))
        if scale_to_meters:
            all_ents = gmsh.model.occ.getEntities()
            gmsh.model.occ.dilate(all_ents, 0.0, 0.0, 0.0, scale, scale, scale)
        gmsh.model.occ.synchronize()

        volumes = gmsh.model.getEntities(dim=3)
        surfaces = gmsh.model.getEntities(dim=2)
        if not volumes:
            raise RuntimeError(f"Gmsh imported 0 volumes from {step_file}")

        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        bbox_size = [float(xmax - xmin), float(ymax - ymin), float(zmax - zmin)]

        # Physical volume group
        vol_tags = [v[1] for v in volumes]
        gmsh.model.addPhysicalGroup(3, vol_tags, name="DOMAIN")
        physical_names.append("DOMAIN")

        # Physical boundary surface groups
        wall_tags_for_bl: list[int] = []
        if boundary_mode in ("fluid_sector", "radial_fluid_sector"):
            bc_groups = _classify_fluid_sector_surfaces(
                surfaces,
                z_min=zmin,
                z_max=zmax,
                sector_angle_deg=sector_angle_deg,
                radial_outlet=(boundary_mode == "radial_fluid_sector"),
                tag_shroud=tag_shroud,
            )
            for gname, tags in bc_groups.items():
                if tags:
                    gmsh.model.addPhysicalGroup(2, tags, name=gname)
                    physical_names.append(gname)
            wall_tags_for_bl = list(bc_groups.get("WALL", [])) + list(bc_groups.get("SHROUD", []))
            # Enforce exact 1-to-1 conformal rotational periodic mesh for SU2 MARKER_PERIODIC
            if (
                export_su2
                and len(bc_groups["PERIODIC_1"]) == len(bc_groups["PERIODIC_2"])
                and len(bc_groups["PERIODIC_1"]) > 0
            ):
                def _zr_key(surf_tag: int) -> tuple[float, float]:
                    cx, cy, cz = gmsh.model.occ.getCenterOfMass(2, surf_tag)
                    return (round(cz, 5), round(math.hypot(cx, cy), 5))

                p1_sorted = sorted(bc_groups["PERIODIC_1"], key=_zr_key)
                p2_sorted = sorted(bc_groups["PERIODIC_2"], key=_zr_key)
                th = math.radians(sector_angle_deg)
                c_th, s_th = math.cos(th), math.sin(th)
                rot_mat = [c_th, -s_th, 0.0, 0.0, s_th, c_th, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                gmsh.model.mesh.setPeriodic(2, p2_sorted, p1_sorted, rot_mat)
        elif boundary_mode == "turbine_sector":
            bc_groups = _classify_turbine_sector_surfaces(surfaces)
            for gname, tags in bc_groups.items():
                if tags:
                    gmsh.model.addPhysicalGroup(2, tags, name=gname)
                    physical_names.append(gname)
        else:
            surf_tags = [s[1] for s in surfaces]
            gmsh.model.addPhysicalGroup(2, surf_tags, name="BOUNDARY")
            physical_names.append("BOUNDARY")

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", min(lc_min_mm, lc_wall_mm if wall_refinement else lc_min_mm) * scale)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_max_mm * scale)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12 if wall_refinement else 10)
        bg_fields: list[int] = []
        if prism_bl and wall_tags_for_bl:
            f_bl = gmsh.model.mesh.field.add("BoundaryLayer")
            gmsh.model.mesh.field.setNumbers(f_bl, "SurfacesList", wall_tags_for_bl)
            gmsh.model.mesh.field.setNumber(f_bl, "Size", bl_first_layer_mm * scale)
            gmsh.model.mesh.field.setNumber(f_bl, "Ratio", bl_ratio)
            gmsh.model.mesh.field.setNumber(f_bl, "NbLayers", bl_layers)
            bl_thick = bl_first_layer_mm * ((bl_ratio**bl_layers - 1.0) / max(bl_ratio - 1.0, 1e-3))
            gmsh.model.mesh.field.setNumber(f_bl, "Thickness", bl_thick * scale)
            gmsh.model.mesh.field.setAsBoundaryLayer(f_bl)
        if wall_refinement and wall_tags_for_bl:
            f_dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", wall_tags_for_bl)
            gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 30)
            f_thresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
            gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", lc_wall_mm * scale)
            gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", lc_max_mm * scale)
            gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.25 * bl_dist_max_mm * scale)
            gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", bl_dist_max_mm * scale)
            bg_fields.append(f_thresh)
        if hole_refine_z_mm:
            # Native Gmsh Distance + Threshold on the exact small cylindrical liner-port faces
            hole_surfs: list[int] = []
            for dim_s, tag_s in surfaces:
                cx_s, cy_s, cz_s = gmsh.model.occ.getCenterOfMass(dim_s, tag_s)
                r_s = math.hypot(cx_s, cy_s)
                x0, y0, z0, x1, y1, z1 = gmsh.model.occ.getBoundingBox(dim_s, tag_s)
                diag = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
                if diag > 12.0 * scale:
                    continue
                for r_c_mm, dr_mm, z_lo_mm, z_hi_mm in hole_refine_z_mm:
                    if abs(r_s - r_c_mm * scale) <= dr_mm * scale and (z_lo_mm * scale) <= cz_s <= (z_hi_mm * scale):
                        hole_surfs.append(tag_s)
                        break
            if hole_surfs:
                f_hd = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(f_hd, "SurfacesList", hole_surfs)
                gmsh.model.mesh.field.setNumber(f_hd, "Sampling", 20)
                f_ht = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(f_ht, "InField", f_hd)
                gmsh.model.mesh.field.setNumber(f_ht, "SizeMin", lc_wall_mm * scale)
                gmsh.model.mesh.field.setNumber(f_ht, "SizeMax", lc_max_mm * scale)
                gmsh.model.mesh.field.setNumber(f_ht, "DistMin", 0.5 * scale)
                gmsh.model.mesh.field.setNumber(f_ht, "DistMax", 3.5 * scale)
                bg_fields.append(f_ht)
        if len(bg_fields) == 1:
            gmsh.model.mesh.field.setAsBackgroundMesh(bg_fields[0])
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        elif len(bg_fields) > 1:
            f_min = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", bg_fields)
            gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay 2D
        gmsh.option.setNumber("Mesh.Algorithm3D", 1 if prism_bl else 10)  # Delaunay for prism BL, HXT for pure tet
        gmsh.option.setNumber("Mesh.Optimize", 1)

        gmsh.model.mesh.generate(3)

        tet_tags, _ = gmsh.model.mesh.getElementsByType(4)  # 4-node tetrahedron
        if len(tet_tags) == 0:
            raise RuntimeError(f"Gmsh generated 0 tetrahedra for {part_name}")
        qualities = np.asarray(gmsh.model.mesh.getElementQualities(tet_tags, "minSICN"), dtype=float)
        if float(np.min(qualities)) < 0.15 and not prism_bl:
            gmsh.model.mesh.optimize("Netgen")
            tet_tags, _ = gmsh.model.mesh.getElementsByType(4)
            qualities = np.asarray(gmsh.model.mesh.getElementQualities(tet_tags, "minSICN"), dtype=float)
        if element_order == 2:
            gmsh.model.mesh.setOrder(2)
            gmsh.model.mesh.optimize("HighOrder")

        node_tags, _, _ = gmsh.model.mesh.getNodes()
        min_sicn = float(np.min(qualities))
        mean_sicn = float(np.mean(qualities))
        num_inv = int(np.sum(qualities <= 0.0))

        # Default Gmsh v4.1 .msh
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.write(str(msh_path))

        # Gmsh v2.2 .msh (required by OpenFOAM gmshToFoam and ElmerGrid 14 2)
        if msh_v2_path is not None:
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.write(str(msh_v2_path))

        if su2_path is not None:
            gmsh.write(str(su2_path))

        if inp_path is not None:
            gmsh.option.setNumber("Mesh.SaveGroupsOfNodes", 1)
            gmsh.option.setNumber("Mesh.SaveAll", 0)
            gmsh.write(str(inp_path))
            _sanitize_calculix_inp(inp_path)

    finally:
        gmsh.finalize()

    return MeshQualityReport(
        part_name=part_name,
        step_path=str(step_file),
        msh_path=str(msh_path),
        msh_v2_path=str(msh_v2_path) if msh_v2_path is not None else None,
        su2_path=str(su2_path) if su2_path is not None else None,
        inp_path=str(inp_path) if inp_path is not None else None,
        scaled_to_meters=scale_to_meters,
        bbox_size_m=bbox_size,
        physical_groups=physical_names,
        num_volumes=len(volumes),
        num_surfaces=len(surfaces),
        num_nodes=int(len(node_tags)),
        num_tets=int(len(tet_tags)),
        min_sicn=min_sicn,
        mean_sicn=mean_sicn,
        num_inverted_tets=num_inv,
    )
