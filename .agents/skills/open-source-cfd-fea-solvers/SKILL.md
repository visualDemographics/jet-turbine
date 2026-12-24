---
name: open-source-cfd-fea-solvers
description: >-
  Solver-specific Docker, meshing, and boundary-condition cheatsheet for SU2 v8.1,
  OpenFOAM 2406, CalculiX, Elmer FEM, and Gmsh 5.0 on Ubuntu 22.04. Use when
  authoring or debugging Phase 2 adapters, meshes, or Dockerfiles.
---

# Open-Source 3D CFD/FEA Solver Runbook

## 1. SU2 v8.1 (Turbomachinery RANS & ParaBlade)
- **Parallel MPI Container (Preferred for >50k-tet meshes):** Use `FROM ubuntu:20.04` (`libmpich12 3.3`) with `mpich` + `SU2-v8.1.0-linux64-mpi.zip` (avoids Ubuntu 22.04 `libmpich12 4.0` ABI segfaults). Always set **`shm_size: "16gb"`** in `docker-compose.yml` — Docker's default `64 MB` `/dev/shm` causes `SIGBUS` (exit code 135) on 32-rank MPICH wall-distance exchange.
- **Required Numerics & Convergence (SU2 v8.1):**
  - **Quiescent Internal Startup (`MACH_NUMBER = 0.05`):** SU2 initializes the interior along `+X` when AOA/sideslip are 0. On axial (`+Z`) or swirling (`θ ≈ 84°`) passages, `MACH_NUMBER = 0.55` blasts flow backwards into trailing edges; always initialize internal turbomachinery at **`MACH_NUMBER = 0.05`**.
  - **2-Stage `ROE → JST` Warm-Start (Preferred over `MUSCL-Roe`):** Stage 1 cold start (`CONV_NUM_METHOD_FLOW = ROE`, `MUSCL_FLOW = NO`, `CFL = 0.25`, `1000` iters) → Stage 2 (`RESTART_SOL = YES`, `CONV_NUM_METHOD_FLOW = JST`, `JST_SENSOR_COEFF = ( 0.5, 0.02..0.03 )`, `CFL = 0.25..0.35`, `8k–20k` iters). Avoid `VENKATAKRISHNAN` with low `K = 0.01` on unstructured rotating meshes (clips smooth gradients and creates artificial rothalpy). Prefer **`SST`** over `SA` on high-turning stationary/diffusing passages (NGV, radial diffuser).
  - Always include `CONV_NUM_METHOD_TURB = SCALAR_UPWIND`, set `CONV_RESIDUAL_MINVAL = -12` (prevents premature stop), use distinct Stage 1/2 `SURFACE_FILENAME`s, wrap sweeps with `|| echo "[WARN]..."` + `.done` markers, and never use invalid key `GRID_MOVEMENT_KIND` (use `GRID_MOVEMENT = ROTATING_FRAME`).
  - **True Signed Flux Integration:** Always compute mass balance with signed outward normals (`np.dot(mvec, n_out)` — radial `n_r` for diffusers/impellers, axial `n_z` for NGV/rotors). **Never** use `abs(dot)`, which counts local wake recirculation as outflow and fabricates `6–10%` mass errors.
- **100% Hex/Prism (0-Tet) Extruded Meshing in Gmsh 5.0:**
  - Prefer 2D blade-to-blade `BoundaryLayer` + `RecombineAll` → 3D spanwise extrusion over isotropic tets.
  - **Mandatory Quality Gates:** (1) Compact out unreferenced spline control nodes (`ORPHANS == 0`, prevents SU2 ParMETIS `free(): invalid size` crash); (2) enforce positive Jacobian **per element** (`NEG_VOL == 0`, fixes opposite winding between BL quads and core quads); (3) use elliptical LE/TE (`sqrt(sin(pi*u))`) + `FanPointsList` O-grid wrapping; (4) for conformal 6-layer tip clearance, pass blade-tip cap surfaces to `ExcludedSurfacesList` on the 2D `BoundaryLayer` field and verify **`WALL ∩ SHROUD == 0`** shared nodes.
- **Stability in Rotating Frame (`ROTATING_FRAME`):**
  - Use `MARKER_INLET = ( INLET, Tt, Pt, nx, ny, nz )` (`Tt` first, then `Pt`) instead of `MARKER_RIEMANN` to avoid low-Mach hub-corner backflow NaNs.
  - Avoid `STANDARD_WALL_FUNCTION` on cold starts (`T_Wall < 0` NaN).
  - Use `MARKER_SHROUD = ( SHROUD )` for stationary casings (or `MARKER_EULER = ( SHROUD )` when the tip gap is coarse).
  - Add `MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )` so `SURFACE_CSV` writes nodal data.
- **ParaBlade & Conformal Wall-Refined Meshing:**
  - Strip complex-step `+0j` from `Blade2DCamberThickness.get_section_coordinates()` via `np.real(...)`.
  - Use `MARKER_PERIODIC` paired with 1:1 conformal `gmsh.model.mesh.setPeriodic()` (sort `PERIODIC_1`/`PERIODIC_2` by `(z_com, r_com)`). Classify periodic planes via `gmsh.model.getNormal()` alignment + tight plane distance (`1e-3 * r_max`) — do **not** filter by `getType() == "Plane"`, because `occ.dilate()` converts OCC planes to `"BSpline surface"`. For wall refinement, attach a Gmsh `Distance` + `Threshold` background field with `Mesh.MeshSizeExtendFromBoundary = 0`.

## 2. CalculiX (`ccx`)
- **Gmsh `.inp` Sanitization:** Add `NSET=NALL` to `*NODE` and strip 2D `CPS3`/`T3D2` element blocks so `ccx` sees pure 3D `C3D4` elements.
- **Bore BC under Thermal Load:** Never apply Cartesian `*BOUNDARY FIXED_BORE, 1, 3, 0.0` or full-length axial `DOF 3 = 0` with `*TEMPERATURE` (creates artificial radial/axial thermal clamping stress). Use `*TRANSFORM, NSET=FIXED_BORE, TYPE=C` with `DOF 2 = 0` (`u_theta = 0`) on the bore and **`DOF 3 = 0` (`u_z = 0`) on a single axial plane (`z = z_mid`) ONLY**, yielding `0.0 MPa` thermal stress under uniform temperature rise, and split Step 1 (pure centrifugal) vs Step 2 (coupled thermal + centrifugal).

## 3. Elmer FEM (`ElmerSolver`)
- Install `libopenblas0` in the Ubuntu 22.04 container, include `Equation 1`, and run serial `ElmerSolver case.sif` on unpartitioned `ElmerGrid 14 2` Gmsh v2.2 meshes.
- Check `Unused keywords:` in `solver.log`: `Spring 1/2/3` requires the `SpringAssembly` (`SpringAssembler`) helper solver in `StressSolve`.

## 4. OpenFOAM 2406 (`opencfd/openfoam-default:2406`)
- Override Docker entrypoint to `["/bin/bash", "-lc"]`, source `/usr/lib/openfoam/openfoam2406/etc/bashrc`, and set `shm_size: "16gb"` in `docker-compose.yml`.
- Export Gmsh v2.2 `.msh` for `gmshToFoam`. **`gmshToFoam` writes all patches as `type patch;`** — immediately patch `WALL` to **`type wall;`** in `constant/polyMesh/boundary` before running `RAS kOmegaSST` wall functions.
- Include `divSchemes { default none; ... }`, `wallDist { method meshWave; }`, `limited 0.5` non-orthogonal damping, and `limitTemperature` in `system/fvOptions`.
- For non-circular combustor ΔP prediction, prescribe sector mass flow via `flowRateInletVelocity` + `p: zeroGradient` at `INLET` and fixed `Ps` at `OUTLET`. Use `topoSet` (`cylinderAnnulusToCell`) + `fvOptions` `scalarSemiImplicitSource` (`volumeMode absolute`) for primary-zone heat release, and confirm cooling annuli are sealed at the rear NGV flange.
