---
description: Non-negotiable physics verification gates, CAD/CFD audit workflow, and environment pins for the KJ-66 micro-turbojet pipeline.
---

# KJ-66 Micro-Turbojet Workspace Rules

## 1. No Fake Physics & Strict Verification Gates
- Never silently fudge efficiencies, correlations, or boundary conditions to make a test or solver pass.
- Always check and report **mass conservation** (`|mdot_in - mdot_out| / mdot`) and **2nd-law bounds** (`0 < eta_is < 1`) before accepting or feeding 3D CFD results into `cycle/`.
- Expose solver artifacts (e.g., thermal clamping stress, unused `.sif` keywords, inducer stall) explicitly in summaries.

## 2. Pre-Launch Cloud Audit Gate
- Before launching any new production GCP Spot stage (`run1`, `run2a`, `run3`), prepare meshes and decks locally, run a first-principles BC/mesh audit, and wait for explicit user approval before creating a VM.
- Always chain local deck-prep commands with `&&` before calling `launch_run.sh` so a local prep error never launches a VM with stale decks.

## 3. Environment & Toolchain Invariants
- Use the local Python 3.13 `.venv` with `numpy>=2.1,<2.4` pinned (`om-pycycle==4.4.0` fails under NumPy 2.4+).
- Do not install heavy 3D Linux solvers (`SU2`, `OpenFOAM`, `CalculiX`, `Elmer`) locally on macOS; run them via `cloud/gcp/launch_run.sh` on GCP Spot VMs.
- Keep `build123d` in Algebra Mode (`Part`, `Pos`, `Rot`, `+`, `-`) with `pytest` geometry/clash gates (`is_valid`, `solids == 1`, `0.0 mm³` assembly clash).
