"""Render publication-grade multi-view (Isometric, Front/Axial, Side/Meridional)
shaded 3D projections directly from the parametric build123d KJ-66 CAD solids.
"""
from __future__ import annotations

import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from kj66.schemas import FlowpathGeometry
from kj66.cad.components import (
    build_casing_and_shroud,
    build_centrifugal_impeller,
    build_combustor_liner,
    build_diffuser,
    build_exhaust_nozzle,
    build_shaft,
    build_shaft_tunnel,
    build_turbine_ngv,
    build_turbine_wheel,
)


def part_to_tris(part, tol: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Tessellate a build123d Part into (vertices [N,3], faces [M,3]) in mm."""
    verts_raw, faces_raw = part.tessellate(tol)
    verts = np.array([[v.X, v.Y, v.Z] for v in verts_raw], dtype=np.float64)
    faces = np.array(faces_raw, dtype=np.int32)
    return verts, faces


def shade_tris(verts: np.ndarray, faces: np.ndarray, base_rgb: tuple[float, float, float],
               light_dir: np.ndarray = np.array([0.45, -0.55, 0.70])) -> np.ndarray:
    """Compute Lambertian + ambient Gouraud-like flat face shading."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normals /= norms
    ld = light_dir / np.linalg.norm(light_dir)
    # Two-sided lighting so inner/back faces also read crisply
    ndotl = np.abs(normals @ ld)
    intensity = 0.30 + 0.70 * ndotl
    rgb = np.clip(np.outer(intensity, np.array(base_rgb)), 0.0, 1.0)
    return rgb


def plot_part_view(
    ax,
    verts: np.ndarray,
    faces: np.ndarray,
    base_rgb: tuple[float, float, float],
    elev: float,
    azim: float,
    title: str = "",
    alpha: float = 1.0,
    light_dir: np.ndarray = np.array([0.45, -0.55, 0.70]),
):
    """Plot a shaded 3D mesh on a matplotlib 3D axis with equal aspect ratio."""
    # Swap axes so Z (engine axis) runs horizontally along matplotlib X for natural engineering views
    # Mapping: plot_x = Z, plot_y = X, plot_z = Y
    p_verts = np.column_stack([verts[:, 2], verts[:, 0], verts[:, 1]])
    tris = p_verts[faces]
    colors = shade_tris(p_verts, faces, base_rgb, light_dir=light_dir)
    if alpha < 1.0:
        rgba = np.column_stack([colors, np.full(len(colors), alpha)])
    else:
        rgba = colors

    poly = Poly3DCollection(tris, facecolors=rgba, edgecolor="none", antialiased=False)
    ax.add_collection3d(poly)

    mins = p_verts.min(axis=0)
    maxs = p_verts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(maxs - mins) * 0.55
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=2)


def render_multiview_grid(items: list[tuple[str, object, tuple[float, float, float], float]],
                          out_path: pathlib.Path, suptitle: str):
    """Render a rows x 3 grid (Isometric, Axial Front, Meridional Side) for a list of parts."""
    n = len(items)
    fig = plt.figure(figsize=(12.0, 3.55 * n), dpi=200, facecolor="white")
    views = [
        ("Isometric View", 24, -48),
        ("Axial (Front) View", 0, -180),
        ("Meridional (Side) View", 0, -90),
    ]
    for r, (label, part, rgb, tol) in enumerate(items):
        verts, faces = part_to_tris(part, tol=tol)
        print(f"  [{label}] {len(verts):,} verts, {len(faces):,} tris")
        iso_azim = -132 if ("Impeller" in label or "Diffuser" in label) else -48
        row_views = [
            ("Isometric View", 24, iso_azim),
            ("Axial (Front) View", 0, -180),
            ("Meridional (Side) View", 0, -90),
        ]
        for c, (vname, elev, azim) in enumerate(row_views):
            ax = fig.add_subplot(n, 3, r * 3 + c + 1, projection="3d")
            title = f"{label} — {vname}" if c == 0 else vname
            plot_part_view(ax, verts, faces, rgb, elev=elev, azim=azim, title=title)
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.995)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.94 if n > 1 else 0.88, bottom=0.01, wspace=0.02, hspace=0.14)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def render_assembly_overview(parts_spec: list[tuple[str, object, tuple[float, float, float], float, float]],
                             out_path: pathlib.Path):
    """Render full-engine assembled isometric + exploded axial cutaway overview."""
    fig = plt.figure(figsize=(13.0, 5.4), dpi=200, facecolor="white")

    # Panel A: Full Engine Isometric (casing semi-transparent so internal architecture is visible)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    all_pts = []
    for name, part, rgb, tol, alpha in parts_spec:
        verts, faces = part_to_tris(part, tol=tol)
        p_verts = np.column_stack([verts[:, 2], verts[:, 0], verts[:, 1]])
        all_pts.append(p_verts)
        tris = p_verts[faces]
        colors = shade_tris(p_verts, faces, rgb)
        rgba = np.column_stack([colors, np.full(len(colors), alpha)])
        poly = Poly3DCollection(tris, facecolors=rgba, edgecolor="none", antialiased=False)
        ax1.add_collection3d(poly)
    pts = np.vstack(all_pts)
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(maxs - mins) * 0.44
    ax1.set_xlim(center[0] - span, center[0] + span)
    ax1.set_ylim(center[1] - span * 0.6, center[1] + span * 0.6)
    ax1.set_zlim(center[2] - span * 0.6, center[2] + span * 0.6)
    ax1.set_box_aspect([1.65, 1.0, 1.0])
    ax1.view_init(elev=22, azim=-52)
    try:
        ax1.set_proj_type("ortho")
    except Exception:
        pass
    ax1.set_axis_off()
    ax1.set_title("(a) Assembled KJ-66 Architecture (Transparent Casing)", fontsize=10.5, fontweight="bold", pad=4)

    # Panel B: Exploded Axial Side View (internal flowpath components separated along Z)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    exploded_offsets = {
        "Impeller": -45.0,
        "Diffuser": -20.0,
        "Shaft": 0.0,
        "Shaft Tunnel": 0.0,
        "Combustor": 18.0,
        "NGV": 48.0,
        "Turbine Wheel": 74.0,
        "Exhaust Nozzle": 102.0,
    }
    exp_pts = []
    for name, part, rgb, tol, _ in parts_spec:
        if name == "Casing":
            continue
        dz = exploded_offsets.get(name, 0.0)
        verts, faces = part_to_tris(part, tol=tol)
        p_verts = np.column_stack([verts[:, 2] + dz, verts[:, 0], verts[:, 1]])
        exp_pts.append(p_verts)
        tris = p_verts[faces]
        colors = shade_tris(p_verts, faces, rgb)
        poly = Poly3DCollection(tris, facecolors=colors, edgecolor="none", antialiased=False)
        ax2.add_collection3d(poly)
    epts = np.vstack(exp_pts)
    emins, emaxs = epts.min(axis=0), epts.max(axis=0)
    ecenter = 0.5 * (emins + emaxs)
    espan = max(emaxs - emins) * 0.46
    ax2.set_xlim(ecenter[0] - espan, ecenter[0] + espan)
    ax2.set_ylim(ecenter[1] - espan * 0.55, ecenter[1] + espan * 0.55)
    ax2.set_zlim(ecenter[2] - espan * 0.55, ecenter[2] + espan * 0.55)
    ax2.set_box_aspect([1.85, 1.0, 1.0])
    ax2.view_init(elev=14, azim=-72)
    try:
        ax2.set_proj_type("ortho")
    except Exception:
        pass
    ax2.set_axis_off()
    ax2.set_title("(b) Exploded Core Flowpath (Intake $\\rightarrow$ Exhaust)", fontsize=10.5, fontweight="bold", pad=4)

    # Legend strip at bottom
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=rgb, edgecolor="#333333", label=name) for name, _, rgb, _, _ in parts_spec]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.12, wspace=0.02)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    geom = FlowpathGeometry.model_validate_json(
        pathlib.Path("artifacts/flowpath_geometry.json").read_text()
    )
    out_dir = pathlib.Path("thesis/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building parametric KJ-66 CAD solids...")
    impeller = build_centrifugal_impeller(geom)
    diffuser = build_diffuser(geom)
    shaft = build_shaft(geom)
    tunnel = build_shaft_tunnel(geom)
    combustor = build_combustor_liner(geom)
    ngv = build_turbine_ngv(geom)
    turbine = build_turbine_wheel(geom)
    nozzle = build_exhaust_nozzle(geom)
    casing = build_casing_and_shroud(geom)

    # Metallic color palette (clean engineering tones)
    c_alu = (0.58, 0.72, 0.86)     # Al-2618 impeller
    c_diff = (0.45, 0.62, 0.76)    # Al-6061 diffuser
    c_steel = (0.42, 0.46, 0.52)   # 4340 tool steel shaft
    c_tun = (0.64, 0.68, 0.73)     # Al shaft tunnel
    c_inc6 = (0.82, 0.52, 0.30)    # Inconel 600 combustor
    c_ngv = (0.76, 0.42, 0.24)     # Inconel 600 NGV
    c_inc7 = (0.68, 0.30, 0.28)    # Cast Inconel 713C turbine wheel
    c_noz = (0.55, 0.50, 0.56)     # Stainless exhaust nozzle
    c_case = (0.75, 0.78, 0.82)    # Stainless outer casing

    print("1/4 Rendering Assembly Overview...")
    render_assembly_overview(
        [
            ("Impeller", impeller, c_alu, 0.22, 1.0),
            ("Diffuser", diffuser, c_diff, 0.25, 1.0),
            ("Shaft", shaft, c_steel, 0.25, 1.0),
            ("Shaft Tunnel", tunnel, c_tun, 0.30, 1.0),
            ("Combustor", combustor, c_inc6, 0.30, 1.0),
            ("NGV", ngv, c_ngv, 0.22, 1.0),
            ("Turbine Wheel", turbine, c_inc7, 0.20, 1.0),
            ("Exhaust Nozzle", nozzle, c_noz, 0.30, 1.0),
            ("Casing", casing, c_case, 0.40, 0.18),
        ],
        out_dir / "cad_assembly_overview.png",
    )

    print("2/4 Rendering Cold Section & Rotor Multi-Views...")
    render_multiview_grid(
        [
            ("Centrifugal Impeller (6+6 Helical)", impeller, c_alu, 0.14),
            ("Radial Wedge Diffuser (15+36 Vanes)", diffuser, c_diff, 0.18),
            ("Stepped Rotor Shaft (165 mm)", shaft, c_steel, 0.18),
        ],
        out_dir / "cad_cold_section_views.png",
        "KJ-66 Cold Section & Rotor Components — Parametric CAD Multi-Views",
    )

    print("3/4 Rendering Hot Section Multi-Views...")
    render_multiview_grid(
        [
            ("Annular Combustor Liner (144 Ports)", combustor, c_inc6, 0.22),
            ("Axial Turbine NGV v4 (15 Vanes)", ngv, c_ngv, 0.15),
            ("Axial Turbine Wheel (23 Blades, Filleted)", turbine, c_inc7, 0.14),
        ],
        out_dir / "cad_hot_section_views.png",
        "KJ-66 Hot Section Components — Parametric CAD Multi-Views",
    )

    print("4/4 Rendering Containment, Support & Exhaust Multi-Views...")
    render_multiview_grid(
        [
            ("Shaft Tunnel (Bearing Housing)", tunnel, c_tun, 0.22),
            ("Outer Casing & Compressor Shroud", casing, c_case, 0.30),
            ("Convergent Exhaust Nozzle & Cone", nozzle, c_noz, 0.22),
        ],
        out_dir / "cad_casing_nozzle_views.png",
        "KJ-66 Structural Containment, Bearing Tunnel & Exhaust Nozzle — Multi-Views",
    )


if __name__ == "__main__":
    main()
