# KJ-66 Micro-Turbojet Aero-Thermo-Mechanical Modeling Pipeline

An open-source, physics-verified, end-to-end modeling pipeline for a **KJ-66 class 75 N micro-turbojet** (`117,000 RPM`, `OPR 2.2`, `ṁ = 0.22 kg/s`, `TIT = 970 K`). It couples 0D/1D cycle, meanline, combustion, and rotordynamics modeling with parametric 3D CAD, ISO 128/129-1 2D millimeter drawings, 100% hex/prism turbomachinery meshing, cloud-executed 3D Linux CFD/FEA, and a reproducible LaTeX scientific report.

---

## Architecture & Toolchain

| Stage | Scope | Open-Source Tools |
| :--- | :--- | :--- |
| **0D Cycle & Off-Design** | Brayton cycle, spool matching, altitude/RPM sweeps | `OpenMDAO`, `om-pycycle`, `CoolProp` |
| **1D Meanline & Combustion** | Centrifugal impeller, 15-wedge diffuser, annular combustor, 15-vane NGV, 23-blade axial rotor | `Cantera`, `scipy`, `numpy` |
| **Rotordynamics** | Critical speeds, gyroscopic whirl splitting, Campbell diagram | `ross-rotordynamics` |
| **Parametric CAD & Drawings** | Zero-clash 3D STEP/STL assemblies, shaded renders, ISO 128/129-1 2D drawings | `build123d` (Algebra Mode), `OpenCASCADE`, `matplotlib` |
| **3D Meshing** | 100% hex/prism extruded blade passages + conformal 6-layer `0.20 mm` tip gaps | `Gmsh 5.0`, `ParaBlade` |
| **3D Cloud CFD / FEA** | Rotating-frame RANS (`SU2 v8.1`), annular combustor (`OpenFOAM 2406`), wheel stress/thermal (`CalculiX`), shaft modal (`Elmer FEM`) | Docker on GCP Spot VMs (`cloud/gcp/`) |
| **Scientific Report** | Reproducible LaTeX thesis (`thesis/main.pdf`) + Overleaf bundle | Docker `texlive/texlive:latest-medium` |

---

## Getting Started

### Prerequisites
- **Python 3.13** (local macOS/Linux workstation)
- **Docker** (optional — required for building `thesis/main.pdf` via TeXLive and for remote Linux CFD/FEA containers)
- **Google Cloud SDK (`gcloud`)** (optional — only needed to launch Phase 2 3D CFD/FEA on GCP Spot VMs)

### 1. Clone and Set Up the Virtual Environment
> **Note:** `om-pycycle==4.4.0` requires `numpy>=2.1,<2.4` (NumPy 2.4+ breaks `om-pycycle`). This constraint is pinned in `pyproject.toml`.

```bash
git clone <repo-url>
cd jet-turbine

python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Verify the Installation (`pytest`)
Run the full unit, physics, and CAD geometry/clash test suite (`is_valid`, `solids == 1`, `0.0 mm³` assembly clash):

```bash
.venv/bin/pytest -q
```

### 3. Run the Coupled 0D/1D + CAD Pipeline
Executes `configs/kj66_75n.yaml` through 0D Brayton cycle, 1D meanline sizing, Cantera combustor screening, ROSS rotordynamics, and `build123d` CAD export into `artifacts/`:

```bash
.venv/bin/python -c "from kj66.pipeline import run_pipeline; run_pipeline()"
```

---

## Common Workflows

### Generate 100% Hex/Prism Turbomachinery Meshes (`Gmsh 5.0`)
```bash
# Truncated r=35.5 mm centrifugal impeller (shrouded + 6-layer 0.20 mm tip gap)
.venv/bin/python -m kj66.mesh.extruded_compressor_mesher

# 15-vane axial turbine NGV v4 (24-deg periodic hex/prism)
.venv/bin/python -m kj66.mesh.extruded_ngv_mesher
```

### Generate Shaded CAD Views & ISO 2D Millimeter Drawings
```bash
# Multi-view shaded 3D CAD renders -> thesis/figures/
.venv/bin/python scripts/render_cad_views.py

# Exact OpenCASCADE HLR ISO 128 / ISO 129-1 2D millimeter drawings (KJ66-DWG-01..03)
.venv/bin/python scripts/generate_iso_drawings.py
```

### Run Phase 2 3D CFD / FEA on GCP Spot VMs
Heavy 3D Linux solvers (`SU2 v8.1`, `OpenFOAM 2406`, `CalculiX`, `Elmer FEM`) are run in Docker on resumable GCP Spot VMs with 4-layer cost/auto-kill safeguards (hypervisor max-run cap, guest OS watchdog, `trap cleanup EXIT`, and `.done` checkpoints).

```bash
# 1. Prepare and audit decks locally first
.venv/bin/python scripts/prepare_step2_closure_decks.py

# 2. Dry-run to inspect commands without provisioning a VM
bash cloud/gcp/launch_run.sh run2c --dry-run

# 3. Launch (stages: run1 = FEA/modal, run2a/2b/2c = SU2 aero, run3 = OpenFOAM combustor)
bash cloud/gcp/launch_run.sh run2c
```

### Build the LaTeX Report (`thesis/main.pdf`)
```bash
cd thesis
./build.sh --docker   # Compiles thesis/main.pdf via Docker TeXLive (0 warnings/errors)
./build.sh --zip      # Packages thesis/thesis_overleaf.zip for Overleaf upload
```

---

## Verification Standards

All 3D CFD results are gated against **ASME V&V 20 / ERCOFTAC / AIAA G-077** before syncing back into `cycle/`:
- **Mass conservation** (true signed outward-normal flux $\int \rho \mathbf{v}\cdot\hat{\mathbf{n}}\,dA$): `< 1.0%` engineering / `< 0.1%` high-fidelity.
- **Rothalpy & 2nd-law bounds**: `< 1.0%` core rothalpy drift and `0 < η_is < 1`.
- **Residuals & flatness**: `3–5` orders of magnitude drop plus flat integral metrics (`PR`, `η_is`, shaft power).

---

## Repository Structure

```text
jet-turbine/
├── configs/            # Canonical EngineSpec YAML (configs/kj66_75n.yaml)
├── src/kj66/           # Core Python package: cycle, meanline, combustor, rotordynamics, cad, mesh
├── adapters/           # Phase 2 solver adapters (su2, openfoam, calculix, elmer)
├── cloud/gcp/          # Resumable GCP Spot launcher, Dockerfiles, and compose definitions
├── scripts/            # Deck generators, post-processors, CAD renderers, ISO drawing scripts
├── tests/              # pytest physics, schema, and zero-clash CAD geometry verification gates
├── thesis/             # LaTeX scientific report (main.tex, chapters/, figures/, build.sh)
├── artifacts/          # Generated JSON specs, STEP/STL CAD, SU2 meshes, and Phase 2 results
└── AGENTS.md           # Non-negotiable physics verification gates and workflow invariants
```
