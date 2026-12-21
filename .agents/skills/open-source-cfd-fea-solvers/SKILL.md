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
- **Required Numerics & Fine-Mesh Convergence:**
  - Always include `CONV_NUM_METHOD_FLOW = ROE` and `CONV_NUM_METHOD_TURB = SCALAR_UPWIND`.
  - On `~250k–320k`-tet meshes, set **`CONV_RESIDUAL_MINVAL = -10`** (default `-6` triggers prematurely around iter ~23 before mass flow flushes).
  - Use **2-stage warm-start**: Stage 1 cold start (`MUSCL_FLOW = NO`, `CFL = 0.20..0.35`, `3000–4000` iters) → Stage 2 (`RESTART_SOL = YES`, `MUSCL_FLOW = YES`, `SLOPE_LIMITER_FLOW = VENKATAKRISHNAN`, `CFL = 0.10..0.25`). Always give Stage 1 and Stage 2 distinct `SURFACE_FILENAME`s (`_s1` vs `_s2`) so a Stage 2 blowup never overwrites a converged Stage 1 CSV, and wrap sweeps with `|| echo "[WARN]..."` + `.done` markers.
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
- **Bore BC under Thermal Load:** Never apply Cartesian `*BOUNDARY FIXED_BORE, 1, 3, 0.0` with `*TEMPERATURE` (creates artificial bore stress opposing free thermal expansion). Use `*TRANSFORM, NSET=FIXED_BORE, TYPE=C` with `FIXED_BORE, 2, 3, 0.0`, and split Step 1 (pure centrifugal) vs Step 2 (coupled thermal + centrifugal).

## 3. Elmer FEM (`ElmerSolver`)
- Install `libopenblas0` in the Ubuntu 22.04 container, include `Equation 1`, and run serial `ElmerSolver case.sif` on unpartitioned `ElmerGrid 14 2` Gmsh v2.2 meshes.
- Check `Unused keywords:` in `solver.log`: `Spring 1/2/3` requires the `SpringAssembly` (`SpringAssembler`) helper solver in `StressSolve`.

## 4. OpenFOAM 2406 (`opencfd/openfoam-default:2406`)
- Override Docker entrypoint to `["/bin/bash", "-lc"]`, source `/usr/lib/openfoam/openfoam2406/etc/bashrc`, and set `shm_size: "16gb"` in `docker-compose.yml`.
- Export Gmsh v2.2 `.msh` for `gmshToFoam`. **`gmshToFoam` writes all patches as `type patch;`** — immediately patch `WALL` to **`type wall;`** in `constant/polyMesh/boundary` before running `RAS kOmegaSST` wall functions.
- Include `divSchemes { default none; ... }`, `wallDist { method meshWave; }`, `limited 0.5` non-orthogonal damping, and `limitTemperature` in `system/fvOptions`.
- For non-circular combustor ΔP prediction, prescribe sector mass flow via `flowRateInletVelocity` + `p: zeroGradient` at `INLET` and fixed `Ps` at `OUTLET`. Use `topoSet` (`cylinderAnnulusToCell`) + `fvOptions` `scalarSemiImplicitSource` (`volumeMode absolute`) for primary-zone heat release, and confirm cooling annuli are sealed at the rear NGV flange.
