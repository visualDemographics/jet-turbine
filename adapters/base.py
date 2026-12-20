"""Abstract base contract and job manifest schema for Phase 2 remote 3D solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from kj66.schemas import CycleResult, EngineSpec, FlowpathGeometry, StrictModel


class SolverJobManifest(StrictModel):
    """Serializable remote Linux/Docker execution contract for a Phase 2 3D solver case."""

    solver: str
    case_name: str
    docker_image: str
    remote_command: str
    mesh_file: str
    config_files: list[str]
    expected_outputs: list[str]
    boundary_summary: dict[str, float | str]


class SolverAdapter(ABC):
    """Interface for Phase 2 remote solver deck writers and result parsers."""

    solver_name: str = "abstract"

    @abstractmethod
    def prepare_case(
        self,
        spec: EngineSpec,
        cycle: CycleResult,
        geom: FlowpathGeometry,
        mesh_path: str | Path,
        out_dir: str | Path,
    ) -> SolverJobManifest:
        """Write solver input decks and return a validated remote execution manifest."""

    @abstractmethod
    def parse_results(self, run_dir: str | Path) -> Any:
        """Parse completed solver outputs into canonical KJ-66 schemas or metrics."""
