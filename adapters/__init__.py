"""Step 6 — Phase 2 remote Linux/Docker 3D solver adapter contracts (no local solver execution)."""

from .base import SolverAdapter, SolverJobManifest
from .calculix.calculix_adapter import CalculiXHotSectionAdapter
from .elmer.elmer_adapter import ElmerThermoModalAdapter
from .openfoam.openfoam_adapter import OpenFOAMCombustorAdapter
from .su2.su2_adapter import SU2TurbomachineryAdapter

__all__ = [
    "CalculiXHotSectionAdapter",
    "ElmerThermoModalAdapter",
    "OpenFOAMCombustorAdapter",
    "SU2TurbomachineryAdapter",
    "SolverAdapter",
    "SolverJobManifest",
]
