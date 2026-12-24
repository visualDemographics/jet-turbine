"""Generate ISO 128 / ISO 129-1 2D Dimensioned Mechanical Engineering Drawings (in mm)
directly from the parametric build123d KJ-66 CAD solids using OpenCASCADE HLR projection.

Outputs lossless vector PDFs (for LaTeX) and 200-DPI PNG previews in thesis/figures/:
  - iso_dwg_01_cold_section.pdf  (KJ66-DWG-01: Impeller, Diffuser, Stepped Shaft)
  - iso_dwg_02_hot_section.pdf   (KJ66-DWG-02: Combustor Liner, NGV v4, Turbine Wheel)
  - iso_dwg_03_containment.pdf   (KJ66-DWG-03: Shaft Tunnel, Outer Casing, Exhaust Nozzle)
"""
from __future__ import annotations

import math
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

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

warnings.filterwarnings("ignore", category=DeprecationWarning)


def _edges_to_segments(shape, n_samples_curve: int = 18) -> list[np.ndarray]:
    """Convert projected 2D build123d edges into list of (K, 2) polyline arrays in mm."""
    segs: list[np.ndarray] = []
    for edge in shape.edges():
        try:
            length = edge.length
            if length < 1e-4:
                continue
            gtype = str(edge.geom_type)
            if "LINE" in gtype:
                p0 = edge.position_at(0.0)
                p1 = edge.position_at(1.0)
                segs.append(np.array([[p0.X, p0.Y], [p1.X, p1.Y]], dtype=np.float64))
            else:
                n = max(8, min(32, int(length / 1.5) + 6))
                ts = np.linspace(0.0, 1.0, n)
                pts = np.array([[edge.position_at(float(t)).X, edge.position_at(float(t)).Y] for t in ts], dtype=np.float64)
                segs.append(pts)
        except Exception:
            continue
    return segs


def project_hlr(part, origin: tuple[float, float, float], up: tuple[float, float, float],
                use_fast_edges: bool = False, align_left_zero: bool = False) -> tuple[list[np.ndarray], list[np.ndarray], tuple[float, float, float, float]]:
    """Project a 3D build123d Part to 2D using exact OpenCASCADE HLR (visible + hidden lines).
    When align_left_zero=True (for meridional/side views), shifts projected coordinates so
    xmin = 0.0 and y is centered at 0.0, guaranteeing 1:1 alignment with 0..L millimeter dimensions.
    """
    if not use_fast_edges:
        vis, hid = part.project_to_viewport(origin, viewport_up=up)
        vis_segs = _edges_to_segments(vis)
        hid_segs = _edges_to_segments(hid)
    else:
        o = np.array(origin, dtype=np.float64)
        z_cam = o / np.linalg.norm(o)
        u_vec = np.array(up, dtype=np.float64)
        x_cam = np.cross(u_vec, z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        vis_segs = []
        hid_segs = []
        for edge in part.edges():
            try:
                L = edge.length
                if L < 0.05:
                    continue
                n = 2 if "LINE" in str(edge.geom_type) else max(8, min(20, int(L / 2.0) + 6))
                ts = np.linspace(0.0, 1.0, n)
                p3 = np.array([[edge.position_at(float(t)).X, edge.position_at(float(t)).Y, edge.position_at(float(t)).Z] for t in ts])
                px = p3 @ x_cam
                py = p3 @ y_cam
                pz = p3 @ z_cam
                seg = np.column_stack([px, py])
                if pz.mean() >= -1.0:
                    vis_segs.append(seg)
                else:
                    hid_segs.append(seg)
            except Exception:
                continue

    all_pts = np.vstack(vis_segs + hid_segs) if (vis_segs or hid_segs) else np.zeros((2, 2))
    xmin, xmax = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    ymin, ymax = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    if align_left_zero:
        dx = -xmin
        dy = -0.5 * (ymin + ymax)
        vis_segs = [s + np.array([dx, dy]) for s in vis_segs]
        hid_segs = [s + np.array([dx, dy]) for s in hid_segs]
        bbox = (0.0, xmax - xmin, ymin + dy, ymax + dy)
    else:
        dx = -0.5 * (xmin + xmax)
        dy = -0.5 * (ymin + ymax)
        vis_segs = [s + np.array([dx, dy]) for s in vis_segs]
        hid_segs = [s + np.array([dx, dy]) for s in hid_segs]
        bbox = (xmin + dx, xmax + dx, ymin + dy, ymax + dy)
    return vis_segs, hid_segs, bbox


def draw_projected_view(ax, vis_segs, hid_segs, bbox, centerlines: str = "both"):
    """Render ISO 128-20 visible (thick continuous), hidden (thin dashed), and centerlines (thin dash-dot)."""
    if hid_segs:
        lc_h = LineCollection(hid_segs, colors="#6b7280", linewidths=0.45, linestyles=(0, (3.5, 2.2)), zorder=2)
        ax.add_collection(lc_h)
    if vis_segs:
        lc_v = LineCollection(vis_segs, colors="#0f172a", linewidths=0.95, linestyles="solid", zorder=3)
        ax.add_collection(lc_v)

    xmin, xmax, ymin, ymax = bbox
    xc, yc = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    ext = max(xmax - xmin, ymax - ymin) * 0.07
    if centerlines in ("both", "h"):
        ax.plot([xmin - ext, xmax + ext], [yc, yc], color="#b91c1c", linewidth=0.50,
                linestyle=(0, (8, 2.5, 1.5, 2.5)), zorder=4)
    if centerlines in ("both", "v"):
        ax.plot([xc, xc], [ymin - ext, ymax + ext], color="#b91c1c", linewidth=0.50,
                linestyle=(0, (8, 2.5, 1.5, 2.5)), zorder=4)


def dim_h(ax, x1: float, x2: float, y_ref: float, y_dim: float, label: str, fontsize: float = 6.8):
    """ISO 129-1 horizontal millimeter dimension with extension lines and filled arrowheads."""
    sgn = 1.0 if y_dim >= y_ref else -1.0
    gap = 1.2 * sgn
    over = 1.6 * sgn
    # Extension lines
    ax.plot([x1, x1], [y_ref + gap, y_dim + over], color="#334155", linewidth=0.45, zorder=5)
    ax.plot([x2, x2], [y_ref + gap, y_dim + over], color="#334155", linewidth=0.45, zorder=5)
    # Dimension arrow line
    ax.annotate("", xy=(x1, y_dim), xytext=(x2, y_dim),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.16",
                                color="#0f172a", lw=0.60, shrinkA=0, shrinkB=0), zorder=6)
    # Label placed cleanly above dimension line with white halo
    ax.text(0.5 * (x1 + x2), y_dim + (1.2 if sgn > 0 else 0.9), label,
            ha="center", va="bottom", fontsize=fontsize, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88), zorder=7)


def dim_v(ax, x_ref: float, y1: float, y2: float, x_dim: float, label: str, fontsize: float = 6.8):
    """ISO 129-1 vertical millimeter dimension with extension lines and filled arrowheads."""
    sgn = 1.0 if x_dim >= x_ref else -1.0
    gap = 1.2 * sgn
    over = 1.6 * sgn
    ax.plot([x_ref + gap, x_dim + over], [y1, y1], color="#334155", linewidth=0.45, zorder=5)
    ax.plot([x_ref + gap, x_dim + over], [y2, y2], color="#334155", linewidth=0.45, zorder=5)
    ax.annotate("", xy=(x_dim, y1), xytext=(x_dim, y2),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.16",
                                color="#0f172a", lw=0.60, shrinkA=0, shrinkB=0), zorder=6)
    ax.text(x_dim + (1.2 if sgn > 0 else -1.2), 0.5 * (y1 + y2), label,
            ha="left" if sgn > 0 else "right", va="center", fontsize=fontsize, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88), zorder=7)


def dim_leader(ax, xy_target: tuple[float, float], xy_text: tuple[float, float], label: str,
               ha: str = "left", fontsize: float = 6.3):
    """ISO 129-1 leader callout with filled arrow and crisp note."""
    ax.annotate(label, xy=xy_target, xytext=xy_text, ha=ha, va="center",
                fontsize=fontsize, fontweight="bold", color="#1e293b",
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16",
                                color="#334155", lw=0.55, connectionstyle="arc3,rad=0.0"),
                bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.90), zorder=8)


def draw_iso_sheet_frame(fig, dwg_no: str, title: str, material: str, scale_note: str):
    """Draw ISO 7200 A4-landscape border, zone ticks, title block, and First-Angle projection symbol."""
    ax_f = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_f.set_xlim(0, 297)
    ax_f.set_ylim(0, 210)
    ax_f.set_axis_off()

    # Outer sheet edge + ISO inner border (10 mm margin, 20 mm left filing margin)
    ax_f.add_patch(Rectangle((12, 8), 277, 194, fill=False, edgecolor="#0f172a", linewidth=1.2))
    ax_f.add_patch(Rectangle((8, 4), 285, 202, fill=False, edgecolor="#475569", linewidth=0.45))

    # Top header strip
    ax_f.text(16, 197.5, f"ISO 128 / ISO 129-1 ENGINEERING DRAWING — {title.upper()}",
              fontsize=9.2, fontweight="bold", color="#0f172a", va="center")
    ax_f.text(285, 197.5, "ALL DIMENSIONS IN MILLIMETERS (mm)",
              fontsize=7.6, fontweight="bold", color="#b91c1c", ha="right", va="center")
    ax_f.plot([12, 289], [193.5, 193.5], color="#0f172a", linewidth=0.7)

    # ISO 7200 Title Block (bottom right: x=175..289, y=8..30)
    tb_x, tb_y, tb_w, tb_h = 175, 8, 114, 22
    ax_f.add_patch(Rectangle((tb_x, tb_y), tb_w, tb_h, facecolor="#f8fafc", edgecolor="#0f172a", linewidth=1.0))
    ax_f.plot([tb_x, tb_x + tb_w], [tb_y + 11, tb_y + 11], color="#0f172a", linewidth=0.6)
    ax_f.plot([tb_x, tb_x + tb_w], [tb_y + 5.5, tb_y + 5.5], color="#0f172a", linewidth=0.5)
    ax_f.plot([tb_x + 28, tb_x + 28], [tb_y, tb_y + 11], color="#0f172a", linewidth=0.6)
    ax_f.plot([tb_x + 76, tb_x + 76], [tb_y, tb_y + 11], color="#0f172a", linewidth=0.6)

    # Title block text
    ax_f.text(tb_x + 2.5, tb_y + 17.5, "KJ-66 MICRO-TURBOJET (75 N) — " + title, fontsize=6.8, fontweight="bold", color="#0f172a")
    ax_f.text(tb_x + 2.5, tb_y + 13.0, f"Material: {material}", fontsize=6.0, color="#334155")
    ax_f.text(tb_x + 30, tb_y + 7.4, f"UNITS: mm  |  {scale_note}", fontsize=5.8, fontweight="bold", color="#0f172a")
    ax_f.text(tb_x + 30, tb_y + 2.0, "STANDARD: ISO 128 / ISO 129-1", fontsize=5.6, color="#334155")
    ax_f.text(tb_x + 78, tb_y + 7.4, f"DWG: {dwg_no}", fontsize=6.2, fontweight="bold", color="#0f172a")
    ax_f.text(tb_x + 78, tb_y + 2.0, "PROJ: FIRST ANGLE", fontsize=5.6, color="#334155")

    # Official ISO First-Angle Projection Symbol (in box x=175..203, y=8..19)
    # Truncated cone on left, concentric circles on right
    cx_cone = tb_x + 8.5
    cy_sym = tb_y + 5.5
    cone = Polygon([(cx_cone - 4.5, cy_sym - 1.6), (cx_cone + 4.5, cy_sym - 3.0),
                    (cx_cone + 4.5, cy_sym + 3.0), (cx_cone - 4.5, cy_sym + 1.6)],
                   closed=True, fill=False, edgecolor="#0f172a", linewidth=0.75)
    ax_f.add_patch(cone)
    cx_circ = tb_x + 20.5
    ax_f.add_patch(Circle((cx_circ, cy_sym), 3.0, fill=False, edgecolor="#0f172a", linewidth=0.75))
    ax_f.add_patch(Circle((cx_circ, cy_sym), 1.6, fill=False, edgecolor="#0f172a", linewidth=0.75))
    ax_f.plot([cx_cone - 6.0, cx_circ + 4.5], [cy_sym, cy_sym], color="#b91c1c", linewidth=0.4, linestyle="-.")
    ax_f.plot([cx_circ, cx_circ], [cy_sym - 4.2, cy_sym + 4.2], color="#b91c1c", linewidth=0.4, linestyle="-.")


def _setup_ortho_ax(fig, rect, xlim, ylim, title: str):
    ax = fig.add_axes(rect)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title(title, fontsize=7.8, fontweight="bold", color="#1e293b", pad=3)
    return ax


def make_sheet_01_cold_section(geom: FlowpathGeometry, out_dir: pathlib.Path):
    """KJ66-DWG-01: Centrifugal Impeller, Radial Wedge Diffuser, Stepped Rotor Shaft."""
    print("Generating KJ66-DWG-01 (Cold Section & Shaft)...")
    imp = build_centrifugal_impeller(geom)
    diff = build_diffuser(geom)
    shaft = build_shaft(geom)

    fig = plt.figure(figsize=(11.69, 8.27), dpi=200, facecolor="white")  # Exact A4 landscape
    draw_iso_sheet_frame(fig, "KJ66-DWG-01", "Cold Section & Rotor Shaft",
                         "Al-2618 (Imp) / Al-6061 (Diff) / 4340 Steel (Shaft)", "SCALE: NTS (EXACT mm)")

    # --- ROW 1 LEFT: Centrifugal Impeller (Axial Front + Meridional Side) ---
    v_imp_f, h_imp_f, bb_if = project_hlr(imp, (0, 0, -500), (0, 1, 0))
    ax1 = _setup_ortho_ax(fig, [0.055, 0.50, 0.24, 0.39], (-52, 56), (-50, 50),
                          "1. CENTRIFUGAL IMPELLER — AXIAL VIEW")
    draw_projected_view(ax1, v_imp_f, h_imp_f, bb_if, "both")
    dim_v(ax1, 33.0, -33.0, 33.0, 42.0, "Ø66.0")
    dim_v(ax1, -23.1, -23.1, 23.1, -40.0, "Ø46.2")
    dim_leader(ax1, (0.0, 6.75), (-34.0, 39.0), "Ø13.5 HUB / Ø7.0 BORE", ha="left")
    dim_leader(ax1, (22.0, -24.0), (14.0, -44.0), "6+6 HELICAL BLADES\n25° EXIT BACKSWEEP", ha="left")

    v_imp_s, h_imp_s, bb_is = project_hlr(imp, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax2 = _setup_ortho_ax(fig, [0.30, 0.50, 0.20, 0.39], (-14, 48), (-50, 50),
                          "MERIDIONAL VIEW")
    draw_projected_view(ax2, v_imp_s, h_imp_s, bb_is, "h")
    dim_h(ax2, 0.0, 31.0, 33.0, 41.0, "31.0")
    dim_h(ax2, 5.0, 27.5, -33.0, -42.0, "22.5 BLADE")
    dim_h(ax2, 22.8, 27.5, 33.0, 35.0, "4.7")

    # --- ROW 1 RIGHT: Radial Wedge Diffuser (Axial Front + Meridional Side) ---
    v_dif_f, h_dif_f, bb_df = project_hlr(diff, (0, 0, -500), (0, 1, 0))
    ax3 = _setup_ortho_ax(fig, [0.51, 0.50, 0.28, 0.39], (-76, 82), (-74, 74),
                          "2. RADIAL WEDGE DIFFUSER — AXIAL VIEW")
    draw_projected_view(ax3, v_dif_f, h_dif_f, bb_df, "both")
    dim_v(ax3, 53.7, -53.7, 53.7, 65.0, "Ø107.4")
    dim_v(ax3, -45.5, -45.5, 45.5, -64.0, "Ø91.0")
    dim_leader(ax3, (33.25, 0.0), (12.0, -64.0), "Ø66.5 INLET / Ø72.0 LE", ha="left")
    dim_leader(ax3, (38.0, 38.0), (-58.0, 62.0), "15× WEDGES + 36× DESWIRL", ha="left")

    v_dif_s, h_dif_s, bb_ds = project_hlr(diff, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax4 = _setup_ortho_ax(fig, [0.80, 0.50, 0.16, 0.39], (-14, 38), (-74, 74),
                          "MERIDIONAL VIEW")
    draw_projected_view(ax4, v_dif_s, h_dif_s, bb_ds, "h")
    dim_h(ax4, 0.0, 20.0, 53.7, 64.0, "20.0")
    dim_h(ax4, 0.0, 6.5, -53.7, -64.0, "6.5 CH.")

    # --- ROW 2: Stepped Rotor Shaft (Full Length Side + Axial) ---
    v_sh_s, h_sh_s, bb_ss = project_hlr(shaft, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax5 = _setup_ortho_ax(fig, [0.06, 0.16, 0.56, 0.28], (-12, 182), (-32, 34),
                          "3. STEPPED ROTOR SHAFT (TOOL STEEL 4340) — LONGITUDINAL VIEW")
    draw_projected_view(ax5, v_sh_s, h_sh_s, bb_ss, "h")
    dim_h(ax5, 0.0, 165.0, 7.25, 22.0, "165.0 OVERALL LENGTH")
    dim_h(ax5, 48.0, 135.0, -7.25, -21.0, "87.0 BEARING SPAN (2× ISO 608 C3)")
    dim_h(ax5, 0.0, 48.0, -7.25, -13.5, "48.0")
    dim_h(ax5, 135.0, 165.0, -7.25, -13.5, "30.0")
    dim_v(ax5, 90.0, -7.25, 7.25, 171.0, "Ø14.5")
    dim_leader(ax5, (44.0, 4.0), (12.0, 15.0), "Ø8.0 JOURNALS (2×)", ha="left")

    fig.savefig(out_dir / "iso_dwg_01_cold_section.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "iso_dwg_01_cold_section.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved iso_dwg_01_cold_section.pdf/.png")


def make_sheet_02_hot_section(geom: FlowpathGeometry, out_dir: pathlib.Path):
    """KJ66-DWG-02: Annular Combustor Liner, Axial Turbine NGV v4, 23-Blade Turbine Wheel."""
    print("Generating KJ66-DWG-02 (Hot Section)...")
    comb = build_combustor_liner(geom)
    ngv = build_turbine_ngv(geom)
    turb = build_turbine_wheel(geom)

    fig = plt.figure(figsize=(11.69, 8.27), dpi=200, facecolor="white")
    draw_iso_sheet_frame(fig, "KJ66-DWG-02", "Hot Section Components",
                         "Inconel 600 (Comb/NGV) / Cast Inconel 713C (Wheel)", "SCALE: NTS (EXACT mm)")

    # --- ROW 1 LEFT: Combustor Liner (Fast edge projection for 144 holes!) ---
    v_cf, h_cf, bb_cf = project_hlr(comb, (0, 0, -500), (0, 1, 0), use_fast_edges=True)
    ax1 = _setup_ortho_ax(fig, [0.055, 0.50, 0.25, 0.39], (-68, 76), (-68, 68),
                          "1. ANNULAR COMBUSTOR — AXIAL VIEW")
    draw_projected_view(ax1, v_cf, h_cf, bb_cf, "both")
    dim_v(ax1, 47.4, -47.4, 47.4, 59.0, "Ø94.8")
    dim_v(ax1, -21.5, -21.5, 21.5, -56.0, "Ø43.0")
    dim_leader(ax1, (34.0, 24.0), (-58.0, 56.0), "6× Ø6.0 VAPORIZER STICKS", ha="left")

    v_cs, h_cs, bb_cs = project_hlr(comb, (0, 500, 0), (1, 0, 0), use_fast_edges=True, align_left_zero=True)
    ax2 = _setup_ortho_ax(fig, [0.31, 0.50, 0.24, 0.39], (-16, 94), (-68, 68),
                          "MERIDIONAL VIEW")
    draw_projected_view(ax2, v_cs, h_cs, bb_cs, "h")
    dim_h(ax2, 0.0, 76.0, 47.4, 58.0, "76.0 INNER")
    dim_h(ax2, 3.0, 73.0, -47.4, -58.0, "70.0 OUTER")
    dim_leader(ax2, (38.0, 47.4), (5.0, -46.0), "144× PORTS (+37% AREA), t=0.4", ha="left")

    # --- ROW 1 RIGHT: NGV v4 (15 Vanes) ---
    v_nf, h_nf, bb_nf = project_hlr(ngv, (0, 0, -500), (0, 1, 0))
    ax3 = _setup_ortho_ax(fig, [0.56, 0.50, 0.23, 0.39], (-52, 58), (-54, 54),
                          "2. TURBINE NGV v4 — AXIAL VIEW")
    draw_projected_view(ax3, v_nf, h_nf, bb_nf, "both")
    dim_v(ax3, 35.25, -35.25, 35.25, 44.0, "Ø70.5")
    dim_v(ax3, -22.25, -22.25, 22.25, -42.0, "Ø44.5")
    dim_leader(ax3, (28.0, 18.0), (-45.0, 44.0), "15× VANES, o/s=0.452\nA_th=844 mm²", ha="left")

    v_ns, h_ns, bb_ns = project_hlr(ngv, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax4 = _setup_ortho_ax(fig, [0.80, 0.50, 0.16, 0.39], (-10, 38), (-54, 54),
                          "MERIDIONAL VIEW")
    draw_projected_view(ax4, v_ns, h_ns, bb_ns, "h")
    dim_h(ax4, 0.0, 26.0, 35.25, 44.0, "26.0")
    dim_h(ax4, 4.0, 16.0, -35.25, -44.0, "12.0 c_ax")

    # --- ROW 2: 23-Blade Turbine Wheel ---
    v_tf, h_tf, bb_tf = project_hlr(turb, (0, 0, -500), (0, 1, 0))
    ax5 = _setup_ortho_ax(fig, [0.08, 0.08, 0.28, 0.39], (-52, 58), (-50, 50),
                          "3. AXIAL TURBINE WHEEL (INCONEL 713C) — AXIAL VIEW")
    draw_projected_view(ax5, v_tf, h_tf, bb_tf, "both")
    dim_v(ax5, 33.0, -33.0, 33.0, 42.0, "Ø66.0")
    dim_v(ax5, -22.25, -22.25, 22.25, -41.0, "Ø44.5")
    dim_leader(ax5, (4.0, 0.0), (-44.0, 39.0), "Ø8.0 BORE", ha="left")
    dim_leader(ax5, (28.0, -14.0), (10.0, -43.0), "23× BLADES, 2-TIER FILLET", ha="left")

    v_ts, h_ts, bb_ts = project_hlr(turb, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax6 = _setup_ortho_ax(fig, [0.37, 0.08, 0.22, 0.39], (-14, 26), (-50, 50),
                          "MERIDIONAL VIEW")
    draw_projected_view(ax6, v_ts, h_ts, bb_ts, "h")
    dim_h(ax6, 0.0, 7.6, 33.0, 41.0, "7.6 DISK")
    dim_leader(ax6, (3.8, 28.0), (10.0, 26.0), "c_ax = 7.5\nTE = -56.4°", ha="left")

    fig.savefig(out_dir / "iso_dwg_02_hot_section.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "iso_dwg_02_hot_section.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved iso_dwg_02_hot_section.pdf/.png")


def make_sheet_03_containment(geom: FlowpathGeometry, out_dir: pathlib.Path):
    """KJ66-DWG-03: Shaft Tunnel, Outer Casing & Shroud, Convergent Exhaust Nozzle & Cone."""
    print("Generating KJ66-DWG-03 (Containment, Tunnel & Exhaust)...")
    tun = build_shaft_tunnel(geom)
    cas = build_casing_and_shroud(geom)
    noz = build_exhaust_nozzle(geom)

    fig = plt.figure(figsize=(11.69, 8.27), dpi=200, facecolor="white")
    draw_iso_sheet_frame(fig, "KJ66-DWG-03", "Containment, Bearing Tunnel & Exhaust",
                         "Al-6061 (Tunnel) / SS 304 (Casing & Exhaust Nozzle)", "SCALE: NTS (EXACT mm)")

    # --- ROW 1 LEFT: Shaft Tunnel ---
    v_tf, h_tf, bb_tf = project_hlr(tun, (0, 0, -500), (0, 1, 0))
    ax1 = _setup_ortho_ax(fig, [0.055, 0.50, 0.18, 0.39], (-34, 38), (-34, 34),
                          "1. SHAFT TUNNEL — AXIAL")
    draw_projected_view(ax1, v_tf, h_tf, bb_tf, "both")
    dim_v(ax1, 19.0, -19.0, 19.0, 26.0, "Ø38.0")
    dim_v(ax1, -13.0, -13.0, 13.0, -25.0, "Ø26.0")

    v_ts, h_ts, bb_ts = project_hlr(tun, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax2 = _setup_ortho_ax(fig, [0.24, 0.50, 0.26, 0.39], (-14, 116), (-36, 36),
                          "LONGITUDINAL VIEW")
    draw_projected_view(ax2, v_ts, h_ts, bb_ts, "h")
    dim_h(ax2, 0.0, 100.0, 19.0, 27.0, "100.0")
    dim_leader(ax2, (12.0, 11.0), (32.0, -26.0), "Ø22.0 BEARING SEATS (2× ISO 608)", ha="left")

    # --- ROW 1 RIGHT: Outer Casing & Shroud ---
    v_cf, h_cf, bb_cf = project_hlr(cas, (0, 0, -500), (0, 1, 0))
    ax3 = _setup_ortho_ax(fig, [0.51, 0.50, 0.21, 0.39], (-76, 82), (-78, 78),
                          "2. OUTER CASING — AXIAL")
    draw_projected_view(ax3, v_cf, h_cf, bb_cf, "both")
    dim_v(ax3, 55.5, -55.5, 55.5, 67.0, "Ø111.0")
    dim_v(ax3, -23.3, -23.3, 23.3, -64.0, "Ø46.6")

    v_cs, h_cs, bb_cs = project_hlr(cas, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax4 = _setup_ortho_ax(fig, [0.73, 0.50, 0.24, 0.39], (-16, 184), (-78, 78),
                          "LONGITUDINAL VIEW")
    draw_projected_view(ax4, v_cs, h_cs, bb_cs, "h")
    dim_h(ax4, 0.0, 165.0, 55.5, 67.0, "165.0 CASING")
    dim_leader(ax4, (14.0, 32.0), (18.0, -68.0), "Ø107.4 ID / 0.20 TIP CLR", ha="left")

    # --- ROW 2: Convergent Exhaust Nozzle & Inner Cone ---
    v_nf, h_nf, bb_nf = project_hlr(noz, (0, 0, -500), (0, 1, 0))
    ax5 = _setup_ortho_ax(fig, [0.06, 0.08, 0.25, 0.39], (-50, 56), (-50, 50),
                          "3. EXHAUST NOZZLE & CONE — AXIAL VIEW")
    draw_projected_view(ax5, v_nf, h_nf, bb_nf, "both")
    dim_v(ax5, 33.65, -33.65, 33.65, 42.0, "Ø67.3")
    dim_v(ax5, -26.65, -26.65, 26.65, -40.0, "Ø53.3")

    v_ns, h_ns, bb_ns = project_hlr(noz, (0, 500, 0), (1, 0, 0), align_left_zero=True)
    ax6 = _setup_ortho_ax(fig, [0.32, 0.08, 0.27, 0.39], (-12, 92), (-50, 50),
                          "MERIDIONAL VIEW")
    draw_projected_view(ax6, v_ns, h_ns, bb_ns, "h")
    dim_h(ax6, 0.0, 75.0, 33.65, 42.0, "75.0 TAILCONE")
    dim_h(ax6, 0.0, 24.0, -33.65, -42.0, "24.0 NOZZLE")
    dim_leader(ax6, (75.0, 5.0), (42.0, -28.0), "Ø44.0 → Ø10.0 CONE", ha="left")

    fig.savefig(out_dir / "iso_dwg_03_containment.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "iso_dwg_03_containment.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved iso_dwg_03_containment.pdf/.png")


def main():
    geom = FlowpathGeometry.model_validate_json(pathlib.Path("artifacts/flowpath_geometry.json").read_text())
    out_dir = pathlib.Path("thesis/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_sheet_01_cold_section(geom, out_dir)
    make_sheet_02_hot_section(geom, out_dir)
    make_sheet_03_containment(geom, out_dir)
    print("All 3 ISO 128/129-1 millimeter drawing sheets generated cleanly!")


if __name__ == "__main__":
    main()
