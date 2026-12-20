"""Shared Pydantic base models, aerospace station definitions, and I/O helpers."""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict


class StationID(IntEnum):
    """Standardized aerospace propulsion station numbering."""

    AMBIENT = 0
    COMP_INLET = 2
    COMP_EXIT = 3
    TURB_INLET = 4
    TURB_EXIT = 5
    NOZZLE_THROAT = 8
    NOZZLE_EXIT = 9


class StrictModel(BaseModel):
    """Base Pydantic v2 model enforcing strict schema validation and SI discipline."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def to_json_file(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_json_file(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def to_yaml_file(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump(mode="json")
        out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return out

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> Self:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)
