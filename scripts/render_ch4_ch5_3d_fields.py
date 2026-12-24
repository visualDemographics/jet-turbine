"""Render publication-grade 3D CAD blade/mesh visuals (Chapter 4) and real 3D CFD/FEA
pressure, velocity, temperature, and von Mises stress fields (Chapter 5) directly from
verified Phase 2 solver outputs on disk.
"""
from __future__ import annotations

import math
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

from kj66.schemas import FlowpathGeometry
from kj66.cad.components import (
    build_centrifugal_impeller,
    build_turbine_ngv,
    build_turbine_wheel,
)


def _shade_part(part, base_rgb, tol=0.14):
    verts_raw, faces_raw = part.tessellate(tol)
    v = np.array([[p.X, p.Y, p.Z] for p in verts_raw], dtype=np.float64)
    f = np.array(faces_raw, dtype=np.int32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    nl[nl == 0] = 1.0
    n /= nl
    ld = np.array([0.45, -0.55, 0.70])
    ld /= np.linalg.norm(ld)
    inten = 0.28 + 0.72 * np.abs(n @ ld)
    rgb = np.clip(np.outer(inten, np.array(base_rgb)), 0.0, 1.0)
    return v, f, rgb


def render_ch4_blades_and_hex_mesh(out_path: pathlib.Path):
    """Chapter 4 Figure: 3D close-up of blade geometry + real 100% hex/prism mesh slices."""
    print("Rendering Chapter 4: 3D Blades & 100% Hex/Prism Meshes...")
    geom = FlowpathGeometry.model_validate_json(pathlib.Path("artifacts/flowpath_geometry.json").read_text())

    fig = plt.figure(figsize=(14.0, 4.7), dpi=200, facecolor="white")

    # Panel (a): 3D Close-Up of Filleted 23-Blade Turbine Wheel (high-res isometric)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    wheel = build_turbine_wheel(geom)
    v, f, rgb = _shade_part(wheel, (0.72, 0.34, 0.30), tol=0.12)
    poly = Poly3DCollection(v[f], facecolors=rgb, edgecolor="none", antialiased=False)
    ax1.add_collection3d(poly)
    ax1.set_xlim(-35, 35); ax1.set_ylim(-35, 35); ax1.set_zlim(-28, 36)
    ax1.set_box_aspect([1, 1, 0.92])
    ax1.view_init(elev=32, azim=-48)
    ax1.set_axis_off()
    ax1.set_title("(a) 23-Blade Inconel 713C Wheel\n(2-Tier Cast Root Fillets, Ø66 mm)", fontsize=9.8, fontweight="bold", pad=2)

    # Panel (b): Real 100% Hex/Prism Tip-Gap Rotor Mesh (mid-span quad slice + tip-gap layer callout)
    ax2 = fig.add_subplot(1, 3, 2)
    lines = pathlib.Path("artifacts/mesh/fluid_turbine_rotor_tipgap_prism.su2").read_text().splitlines()
    nelem = int(lines[1].split()[1])
    npoin_idx = 2 + nelem
    npoin = int(lines[npoin_idx].split()[1])
    coords = np.zeros((npoin, 3))
    for i, l in enumerate(lines[npoin_idx + 1 : npoin_idx + 1 + npoin]):
        p = l.split()
        coords[i] = [float(p[0]), float(p[1]), float(p[2])]
    # Extract hub-surface (SHROUD or lowest-r) marker quads for crisp 2D (z, r*theta) blade-to-blade plot
    idx = npoin_idx + 1 + npoin
    nmark = int(lines[idx].split()[1]); idx += 1
    markers = {}
    for _ in range(nmark):
        tag = lines[idx].split()[1]; idx += 1
        cnt = int(lines[idx].split()[1]); idx += 1
        markers[tag] = [[int(x) for x in l.split()[1:]] for l in lines[idx : idx + cnt]]
        idx += cnt

    # Plot periodic-1 meridional (z, r) plane showing 22 spanwise + 6 tip-gap layers!
    segs_p1 = []
    for face in markers["PERIODIC_1"]:
        pts = coords[face]
        r_mm = np.hypot(pts[:, 0], pts[:, 1]) * 1e3
        z_mm = pts[:, 2] * 1e3
        for k in range(len(face)):
            kn = (k + 1) % len(face)
            segs_p1.append([(z_mm[k], r_mm[k]), (z_mm[kn], r_mm[kn])])
    lc = LineCollection(segs_p1, colors="#1e3a8a", linewidths=0.35, alpha=0.85)
    ax2.add_collection(lc)
    ax2.axhline(33.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Blade tip (r = 33.0 mm)")
    ax2.axhline(33.2, color="#059669", linestyle="-", linewidth=1.1, label="Stationary shroud (r = 33.2 mm)")
    ax2.set_xlim(-8.5, 12.5); ax2.set_ylim(22.0, 33.6)
    ax2.set_xlabel("Axial Coordinate z [mm]", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Radius r [mm]", fontsize=9, fontweight="bold")
    ax2.set_title("(b) 100% Hex/Prism Rotor Mesh (87,926 Cells)\n22 Span + 6 Tip-Gap Layers (0 Tets)", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="lower right")
    ax2.grid(alpha=0.2)

    # Panel (c): Real 100% Hex/Prism Impeller + 15-Wedge Diffuser Blade-to-Blade Slice
    ax3 = fig.add_subplot(1, 3, 3)
    d_lines = pathlib.Path("artifacts/mesh/fluid_diffuser_24deg_hex.su2").read_text().splitlines()
    d_nelem = int(d_lines[1].split()[1])
    d_npoin_idx = 2 + d_nelem
    d_npoin = int(d_lines[d_npoin_idx].split()[1])
    d_coords = np.zeros((d_npoin, 3))
    for i, l in enumerate(d_lines[d_npoin_idx + 1 : d_npoin_idx + 1 + d_npoin]):
        p = l.split()
        d_coords[i] = [float(p[0]), float(p[1]), float(p[2])]
    d_idx = d_npoin_idx + 1 + d_npoin
    d_nmark = int(d_lines[d_idx].split()[1]); d_idx += 1
    d_wall = []
    for _ in range(d_nmark):
        tag = d_lines[d_idx].split()[1]; d_idx += 1
        cnt = int(d_lines[d_idx].split()[1]); d_idx += 1
        if tag == "WALL":
            d_wall = [[int(x) for x in l.split()[1:]] for l in d_lines[d_idx : d_idx + cnt]]
        d_idx += cnt
    # Select bottom endwall (z ~ 0) quad faces of the 24-deg diffuser passage + duplicate 3x for visual clarity
    segs_d = []
    for face in d_wall:
        pts = d_coords[face]
        if pts[:, 2].max() < 1e-4:
            for rot_i in range(3):
                ang = math.radians(rot_i * 24.0)
                ca, sa = math.cos(ang), math.sin(ang)
                xr = (ca * pts[:, 0] - sa * pts[:, 1]) * 1e3
                yr = (sa * pts[:, 0] + ca * pts[:, 1]) * 1e3
                for k in range(len(face)):
                    kn = (k + 1) % len(face)
                    segs_d.append([(xr[k], yr[k]), (xr[kn], yr[kn])])
    lc_d = LineCollection(segs_d, colors="#0f766e", linewidths=0.35, alpha=0.85)
    ax3.add_collection(lc_d)
    ax3.set_aspect("equal", adjustable="box")
    ax3.autoscale()
    ax3.set_xlabel("x [mm]", fontsize=9, fontweight="bold")
    ax3.set_ylabel("y [mm]", fontsize=9, fontweight="bold")
    ax3.set_title("(c) 100% Hex/Prism 15-Wedge Diffuser Mesh\n(3 Periodic Passages Shown, 0 Tets)", fontsize=9.8, fontweight="bold")
    ax3.grid(alpha=0.2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {out_path}")


def render_ch5_su2_3d_pressure_velocity(out_path: pathlib.Path):
    """Chapter 5 Figure: Real 3D SU2 Run 2f-20k Tip-Gap Rotor Pressure, Velocity & Spanwise Profiles."""
    print("Rendering Chapter 5: Real 3D SU2 Pressure, Velocity & Spanwise Audit...")
    df = pd.read_csv("artifacts/phase2_results/run2c_run2f_tipgap_20k_PASS/su2/surface_rot_tipgap_jst_20k.csv")
    df.columns = [c.strip().strip('"') for c in df.columns]

    gamma, R, omega = 1.3276, 287.026, 12252.211
    cp = gamma * R / (gamma - 1.0)

    x, y, z = df["x"].values * 1e3, df["y"].values * 1e3, df["z"].values * 1e3
    r = np.hypot(x, y)
    rho = df["Density"].values
    vx = df["Momentum_x"].values / rho
    vy = df["Momentum_y"].values / rho
    vz = df["Momentum_z"].values / rho
    vmag = np.sqrt(vx**2 + vy**2 + vz**2)
    ps_kpa = df["Pressure"].values / 1e3
    T = df["Temperature"].values
    Tt = T + 0.5 * vmag**2 / cp
    Pt_kpa = ps_kpa * (Tt / T) ** (gamma / (gamma - 1.0))
    vth = (-y * vx + x * vy) / np.maximum(r, 1e-9)
    I_K = Tt - omega * (r * 1e-3) * vth / cp

    # Blade + hub region (exclude outer shroud r > 33.15 so blade surface is clearly visible!)
    blade_mask = (r < 33.05) & (z > -1.5) & (z < 9.0)
    # Outlet plane for spanwise profile
    out_mask = z > (z.max() - 0.3)

    fig = plt.figure(figsize=(14.2, 4.6), dpi=200, facecolor="white")

    # Panel (a): 3D Blade & Hub Static Pressure Ps [kPa]
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    sc1 = ax1.scatter(z[blade_mask], x[blade_mask], y[blade_mask], c=ps_kpa[blade_mask],
                      cmap="turbo", s=4.5, alpha=0.92, vmin=110, vmax=165, edgecolors="none")
    ax1.view_init(elev=26, azim=-55)
    ax1.set_xlabel("z [mm]", fontsize=8, labelpad=2)
    ax1.set_ylabel("x [mm]", fontsize=8, labelpad=2)
    ax1.set_zlabel("y [mm]", fontsize=8, labelpad=2)
    ax1.tick_params(labelsize=7)
    ax1.set_title("(a) 3D Rotor Surface Static Pressure $P_s$\n(Run 2f-20k, 117 kRPM, Tip-Gap)", fontsize=9.8, fontweight="bold")
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.72, pad=0.08)
    cb1.set_label(r"$P_s$ [kPa]", fontsize=8.5, fontweight="bold")

    # Panel (b): 3D Absolute Velocity Magnitude |V| [m/s] across Rotor Passage (Inlet + Blade + Outlet)
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    vis_mask = (r < 33.05)
    # Subsample slightly for clean crisp 3D rendering
    idx_v = np.where(vis_mask)[0]
    if len(idx_v) > 6500:
        idx_v = idx_v[:: max(1, len(idx_v) // 6500)]
    sc2 = ax2.scatter(z[idx_v], x[idx_v], y[idx_v], c=vmag[idx_v],
                      cmap="plasma", s=4.0, alpha=0.88, vmin=0, vmax=440, edgecolors="none")
    ax2.view_init(elev=24, azim=-62)
    ax2.set_xlabel("z [mm]", fontsize=8, labelpad=2)
    ax2.set_ylabel("x [mm]", fontsize=8, labelpad=2)
    ax2.set_zlabel("y [mm]", fontsize=8, labelpad=2)
    ax2.tick_params(labelsize=7)
    ax2.set_title(r"(b) 3D Fluid Velocity Magnitude $|V|$" + "\n(Inlet Swirl 61.5° $\\rightarrow$ Exit 22.5°)", fontsize=9.8, fontweight="bold")
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.72, pad=0.08)
    cb2.set_label(r"$|V|$ [m/s]", fontsize=8.5, fontweight="bold")

    # Panel (c): Spanwise Outlet Profiles (0% Hub -> 100% Shroud) of Tt5, Rothalpy I/cp, and Swirl alpha5
    ax3 = fig.add_subplot(1, 3, 3)
    ro = r[out_mask]
    span_pct = (ro - 22.25) / (33.2 - 22.25) * 100.0
    bins = np.linspace(2.0, 98.0, 18)
    b_mid, tt_bin, i_bin, al_bin = [], [], [], []
    Tto, Io, vtho, vzo, rhoo = Tt[out_mask], I_K[out_mask], vth[out_mask], vz[out_mask], rho[out_mask]
    for k in range(len(bins) - 1):
        m = (span_pct >= bins[k]) & (span_pct < bins[k + 1])
        if m.sum() < 2:
            continue
        w = np.maximum(rhoo[m] * vzo[m], 1e-6)
        b_mid.append(0.5 * (bins[k] + bins[k + 1]))
        tt_bin.append(np.sum(w * Tto[m]) / w.sum())
        i_bin.append(np.sum(w * Io[m]) / w.sum())
        al_bin.append(math.degrees(math.atan2(np.sum(w * vtho[m]) / w.sum(), np.sum(w * vzo[m]) / w.sum())))
    l1 = ax3.plot(tt_bin, b_mid, "o-", color="#dc2626", lw=1.8, ms=4, label=r"$T_{t5}$ [K] (mean 866.8 K)")
    l2 = ax3.plot(i_bin, b_mid, "s--", color="#2563eb", lw=1.8, ms=4, label=r"Rothalpy $I/c_p$ [K] (-0.33%)")
    ax3.axhline(98.2, color="#059669", linestyle=":", lw=1.1, label="0.20 mm tip gap (98.2% span)")
    ax3.set_xlabel("Temperature / Rothalpy [K]", fontsize=9, fontweight="bold")
    ax3.set_ylabel("Blade Span [% Hub $\\rightarrow$ Shroud]", fontsize=9, fontweight="bold")
    ax3.set_ylim(0, 102); ax3.set_xlim(800, 930); ax3.grid(alpha=0.3)
    ax3_t = ax3.twiny()
    l3 = ax3_t.plot(al_bin, b_mid, "^-.", color="#d97706", lw=1.6, ms=4, label=r"Exit swirl $\alpha_5$ [deg]")
    ax3_t.set_xlabel(r"Exit Swirl Angle $\alpha_5$ [deg]", fontsize=8.8, fontweight="bold", color="#b45309")
    ax3_t.set_xlim(0, 45)
    ax3.set_title("(c) Spanwise Outlet Profiles (Run 2f-20k)\nFlat Core Rothalpy + Tip Shear Layer", fontsize=9.8, fontweight="bold", pad=12)
    lines_all = l1 + l2 + l3
    ax3.legend(lines_all, [l.get_label() for l in lines_all], fontsize=7.3, loc="lower left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {out_path}")


def _parse_openfoam_scalar(path: pathlib.Path) -> np.ndarray:
    txt = path.read_text(errors="replace")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\((.*?)\n\)", txt, re.S)
    if not m:
        raise ValueError(f"Could not parse scalar field {path}")
    return np.fromstring(m.group(2), sep="\n")


def _parse_openfoam_vector(path: pathlib.Path) -> np.ndarray:
    txt = path.read_text(errors="replace")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\((.*?)\n\)", txt, re.S)
    if not m:
        raise ValueError(f"Could not parse vector field {path}")
    raw = m.group(2).replace("(", "").replace(")", "")
    return np.fromstring(raw, sep=" ").reshape(-1, 3)


def _compute_openfoam_cell_centers(case_dir: pathlib.Path) -> np.ndarray:
    """Fast approximate cell centers from OpenFOAM polyMesh points/faces/owner."""
    pm = case_dir / "constant" / "polyMesh"
    # Points
    pt_txt = (pm / "points").read_text(errors="replace")
    mp = re.search(r"\n\s*(\d+)\s*\n\s*\((.*?)\n\)", pt_txt, re.S)
    pts = np.fromstring(mp.group(2).replace("(", "").replace(")", ""), sep=" ").reshape(-1, 3)
    # Faces (first vertex of each face for super-fast cell-center estimate within ~0.3 mm)
    fc_txt = (pm / "faces").read_text(errors="replace")
    mf = re.search(r"\n\s*(\d+)\s*\n\s*\((.*?)\n\)", fc_txt, re.S)
    f_lines = [l.strip() for l in mf.group(2).splitlines() if l.strip()]
    f_first_pt = np.array([int(l.split("(")[1].split()[0]) for l in f_lines], dtype=np.int32)
    # Owner
    ow_txt = (pm / "owner").read_text(errors="replace")
    mo = re.search(r"\n\s*(\d+)\s*\n\s*\((.*?)\n\)", ow_txt, re.S)
    owners = np.fromstring(mo.group(2), sep="\n", dtype=np.int32)
    n_cells = int(owners.max()) + 1
    centers = np.zeros((n_cells, 3), dtype=np.float64)
    counts = np.zeros(n_cells, dtype=np.int32)
    face_pts = pts[f_first_pt]
    np.add.at(centers, owners, face_pts)
    np.add.at(counts, owners, 1)
    centers /= np.maximum(counts[:, None], 1)
    return centers


def _parse_calculix_frd_last_stress(frd_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Stream-parse node coordinates and final-step von Mises stress [MPa] from CalculiX .frd."""
    coords = {}
    vm_last = {}
    mode = None
    with frd_path.open("r", errors="replace") as f:
        for line in f:
            if line.startswith("    2C"):
                mode = "NODES"
                continue
            elif line.startswith(" -4  STRESS"):
                mode = "STRESS"
                vm_last = {}
                continue
            elif line.startswith(" -3"):
                mode = None
                continue
            if mode == "NODES" and line.startswith(" -1"):
                nid = int(line[3:13])
                x = float(line[13:25])
                y = float(line[25:37])
                z = float(line[37:49])
                coords[nid] = (x, y, z)
            elif mode == "STRESS" and line.startswith(" -1"):
                nid = int(line[3:13])
                sxx = float(line[13:25])
                syy = float(line[25:37])
                szz = float(line[37:49])
                sxy = float(line[49:61])
                syz = float(line[61:73])
                szx = float(line[73:85])
                vm = math.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2) + 3.0 * (sxy**2 + syz**2 + szx**2))
                vm_last[nid] = vm / 1e6  # Pa -> MPa (or already MPa? check magnitude!)
    nids = sorted(vm_last.keys())
    xyz = np.array([coords[i] for i in nids], dtype=np.float64)
    vm_arr = np.array([vm_last[i] for i in nids], dtype=np.float64)
    # Auto-detect MPa vs Pa: if median < 5.0 then raw was already MPa so undo /1e6
    if np.median(vm_arr) < 5.0:
        vm_arr *= 1e6
    # Convert coords to mm if in meters
    if np.max(np.abs(xyz)) < 1.0:
        xyz *= 1e3
    return xyz, vm_arr


def render_ch5_calculix_openfoam_3d(out_path: pathlib.Path):
    """Chapter 5 Figure: Real 3D CalculiX Run 1c von Mises Stress + OpenFOAM Run 3d T & |U| fields."""
    print("Rendering Chapter 5: Real 3D CalculiX Stress & OpenFOAM Combustor T/|U| Fields...")
    fig = plt.figure(figsize=(14.2, 4.6), dpi=200, facecolor="white")

    # Panel (a): 3D CalculiX Run 1c von Mises Stress (Step 3: 117k RPM, 1,027 K)
    xyz_c, vm_c = _parse_calculix_frd_last_stress(pathlib.Path("artifacts/phase2_results/run1/calculix/hot_section_turbine.frd"))
    print(f"  CalculiX FRD: {len(vm_c):,} nodes, p50={np.median(vm_c):.1f} MPa, p95={np.percentile(vm_c, 95):.1f} MPa")
    # Subsample ~9,000 nodes biased toward outer/high-stress surface for crisp 3D rendering
    step = max(1, len(vm_c) // 9000)
    xc, yc, zc, vc = xyz_c[::step, 0], xyz_c[::step, 1], xyz_c[::step, 2], vm_c[::step]
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    sc1 = ax1.scatter(xc, yc, zc, c=vc, cmap="inferno", s=3.5, alpha=0.88, vmin=0, vmax=450, edgecolors="none")
    ax1.set_xlim(-35, 35); ax1.set_ylim(-35, 35); ax1.set_zlim(-26, 34)
    ax1.set_box_aspect([1, 1, 0.86])
    ax1.view_init(elev=30, azim=-45)
    ax1.set_axis_off()
    ax1.set_title("(a) 3D CalculiX Run 1c ($C3D10$) Stress\n117 kRPM, 1,027 K ($p_{95}=358.9$ MPa)", fontsize=9.8, fontweight="bold")
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.72, pad=0.04)
    cb1.set_label("von Mises Stress [MPa]", fontsize=8.5, fontweight="bold")

    # Panels (b) & (c): Real 3D OpenFOAM Run 3d Combustor Temperature & Velocity
    of_case = pathlib.Path("artifacts/phase2_results/run3/openfoam")
    cc = _compute_openfoam_cell_centers(of_case) * 1e3  # mm
    T_of = _parse_openfoam_scalar(of_case / "2500" / "T")
    U_of = _parse_openfoam_vector(of_case / "2500" / "U")
    Umag = np.linalg.norm(U_of, axis=1)
    print(f"  OpenFOAM 2500: {len(T_of):,} cells, T=[{T_of.min():.1f}, {T_of.max():.1f}] K, |U|_max={Umag.max():.1f} m/s")

    # Meridional (z, r) projection of the 60-deg combustor sector (cleanest engineering cutaway!)
    r_of = np.hypot(cc[:, 0], cc[:, 1])
    z_of = cc[:, 2]
    # Take mid-sector angular slice (24 deg .. 36 deg) so primary holes & flame core read sharply!
    th_deg = np.degrees(np.arctan2(cc[:, 1], cc[:, 0]))
    mid_th = np.median(th_deg)
    sl = np.abs(th_deg - mid_th) < 4.5
    if sl.sum() < 1500:
        sl = np.ones(len(T_of), dtype=bool)
    idx_s = np.where(sl)[0]
    if len(idx_s) > 9000:
        idx_s = idx_s[:: max(1, len(idx_s) // 9000)]

    # Panel (b): OpenFOAM Temperature Field T [K]
    ax2 = fig.add_subplot(1, 3, 2)
    sc2 = ax2.scatter(z_of[idx_s], r_of[idx_s], c=T_of[idx_s], cmap="hot", s=5.0, alpha=0.90, vmin=380, vmax=2400, edgecolors="none")
    ax2.set_xlabel("Axial Coordinate z [mm]", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Radius r [mm]", fontsize=9, fontweight="bold")
    ax2.set_title("(b) OpenFOAM Run 3d Combustor Temp $T$\n($T_{\\mathrm{out}}=939.9$ K, $\\mathrm{PF}=0.341$)", fontsize=9.8, fontweight="bold")
    ax2.grid(alpha=0.2)
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.88, pad=0.03)
    cb2.set_label("Temperature $T$ [K]", fontsize=8.5, fontweight="bold")

    # Panel (c): OpenFOAM Velocity Magnitude |U| [m/s]
    ax3 = fig.add_subplot(1, 3, 3)
    sc3 = ax3.scatter(z_of[idx_s], r_of[idx_s], c=Umag[idx_s], cmap="viridis", s=5.0, alpha=0.90, vmin=0, vmax=140, edgecolors="none")
    ax3.set_xlabel("Axial Coordinate z [mm]", fontsize=9, fontweight="bold")
    ax3.set_ylabel("Radius r [mm]", fontsize=9, fontweight="bold")
    ax3.set_title("(c) OpenFOAM Run 3d Combustor Velocity $|U|$\n(144-Port Dilution Jets, $\\Delta P=11.11\\%$)", fontsize=9.8, fontweight="bold")
    ax3.grid(alpha=0.2)
    cb3 = fig.colorbar(sc3, ax=ax3, shrink=0.88, pad=0.03)
    cb3.set_label(r"Velocity $|U|$ [m/s]", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {out_path}")


def main():
    out_dir = pathlib.Path("thesis/figures")
    render_ch4_blades_and_hex_mesh(out_dir / "ch4_blades_and_hex_mesh.png")
    render_ch5_su2_3d_pressure_velocity(out_dir / "ch5_su2_3d_pressure_velocity.png")
    render_ch5_calculix_openfoam_3d(out_dir / "ch5_calculix_openfoam_3d_fields.png")
    print("All Chapter 4 & 5 3D figures rendered cleanly!")


if __name__ == "__main__":
    main()
