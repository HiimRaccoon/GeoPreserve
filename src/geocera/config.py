"""Read the scientific configuration independently of deployment settings."""

from dataclasses import dataclass
import json
from pathlib import Path

from .artifacts import canonical_bytes, digest
from .records import Record


@dataclass(frozen=True)
class Stage0Rules:
    root_seed: int = 42
    class_count: int = 124
    seed: int = 42
    head_min: int = 100
    medium_min: int = 20
    tail_slots_per_source: int = 4


STAGE0_RULES = Stage0Rules()


@dataclass(frozen=True)
class Config:
    scientific: Record
    deployment: Record
    schema_version: int = 1

    @property
    def stage0(self) -> Stage0Rules:
        split = self.scientific.get("split")
        if not isinstance(split, dict):
            raise ValueError("scientific.split must be an object")
        if unknown := split.keys() - {"seed", "head_min", "medium_min", "tail_slots_per_source"}:
            raise ValueError(f"Unknown scientific.split settings: {', '.join(sorted(unknown))}")
        values = {"root_seed": self.scientific.get("root_seed"),
                  "class_count": self.scientific.get("class_count"), **split}
        for key in Stage0Rules.__dataclass_fields__:
            expected = getattr(STAGE0_RULES, key)
            actual = values.get(key)
            if type(actual) is not int or actual != expected:
                raise ValueError(f"Stage 0 requires {key}={expected}")
        return Stage0Rules(**values)

    @property
    def fingerprint(self) -> str:
        return digest(canonical_bytes({
            "schema_version": self.schema_version, "scientific": self.scientific,
        }))


def load_config(path: Path) -> Config:
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")
    if set(raw) - {"schema_version", "scientific", "deployment"}:
        raise ValueError("Unknown configuration keys")
    scientific = raw.get("scientific")
    deployment = raw.get("deployment", {})
    if not isinstance(scientific, dict) or not isinstance(deployment, dict):
        raise ValueError("scientific and deployment must be objects")
    canonical_bytes(raw)
    config = Config(scientific, deployment)
    config.stage0
    return config
