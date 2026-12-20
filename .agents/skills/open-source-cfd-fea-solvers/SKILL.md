---
name: open-source-cfd-fea-solvers
description: >-
  Solver-specific Docker, meshing, and boundary-condition cheatsheet for SU2 v8.1,
  OpenFOAM 2406, CalculiX, Elmer FEM, and Gmsh 5.0 on Ubuntu 22.04. Use when
  authoring or debugging Phase 2 adapters, meshes, or Dockerfiles.
---

# Open-Source 3D CFD/FEA Solver Runbook

## 1. SU2 v8.1 (Turbomachinery RANS)
- **Container:** Precompiled `SU2-v8.1.0-linux64-mpi.zip` segfaults on Ubuntu 22.04 (`libmpich12 4.0` ABI mismatch). Use `SU2-v8.1.0-linux64.zip` (non-MPI) and run compressor/turbine sectors concurrently (`&` + `wait`) on `n2-standard-8`.
- **Required Numerics:** Always include `CONV_NUM_METHOD_FLOW = ROE` and `CONV_NUM_METHOD_TURB = SCALAR_UPWIND`.
- **Stability in Rotating Frame (`ROTATING_FRAME`):**
  - Use `MARKER_INLET = ( INLET, Tt, Pt, nx, ny, nz )` (note `Tt` first, then `Pt`) instead of `MARKER_RIEMANN` to avoid low-Mach hub-corner backflow NaNs.
  - Avoid `STANDARD_WALL_FUNCTION` on cold starts (`T_Wall < 0` NaN).
  - Lock constant `CFL_NUMBER = 0.25..0.5` (`CFL_ADAPT = NO`, `CFL_REDUCTION_TURB = 0.25`) with `MUSCL_FLOW = NO` until mass flow converges (`|mdot_in - mdot_out| / mdot < 1%`).
  - Use `MARKER_SHROUD = ( SHROUD )` for stationary casings (or `MARKER_EULER = ( SHROUD )` if the tip gap is only ~1 tet cell thick).
  - Add `MARKER_PLOTTING = ( INLET, OUTLET, WALL, SHROUD )` so `SURFACE_CSV` writes nodal data.
- **Periodicity:** Always use `MARKER_PERIODIC` (never `MARKER_SYM` for swirling flow) paired with 1-to-1 conformal `gmsh.model.mesh.setPeriodic()`. Sort `PERIODIC_1`/`PERIODIC_2` faces by `(z_com, r_com)` before `setPeriodic` and verify equal triangle counts.

## 2. CalculiX (`ccx`)
- **Gmsh `.inp` Sanitization:** Add `NSET=NALL` to `*NODE` and strip 2D `CPS3`/`T3D2` element blocks so `ccx` sees pure 3D `C3D4` elements.
- **Bore BC under Thermal Load:** Never apply Cartesian `*BOUNDARY FIXED_BORE, 1, 3, 0.0` with `*TEMPERATURE` (creates artificial bore stress opposing free thermal expansion). Use `*TRANSFORM, NSET=FIXED_BORE, TYPE=C` with `FIXED_BORE, 2, 3, 0.0`, and split Step 1 (pure centrifugal) vs Step 2 (coupled thermal + centrifugal).

## 3. Elmer FEM (`ElmerSolver`)
- Install `libopenblas0` in the Ubuntu 22.04 container, include `Equation 1`, and run serial `ElmerSolver case.sif` on unpartitioned `ElmerGrid 14 2` Gmsh v2.2 meshes.
- Check `Unused keywords:` in `solver.log`: `Spring 1/2/3` requires the `SpringAssembly` (`SpringAssembler`) helper solver in `StressSolve`.

## 4. OpenFOAM 2406 (`opencfd/openfoam-default:2406`)
- Override Docker entrypoint to `["/bin/bash", "-lc"]` and source `/usr/lib/openfoam/openfoam2406/etc/bashrc`.
- Export Gmsh v2.2 `.msh` for `gmshToFoam`, include `divSchemes { default none; ... }`, `limited 0.5` non-orthogonal damping, and `limitTemperature` in `system/fvOptions`.
