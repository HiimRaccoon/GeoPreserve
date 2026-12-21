"""Read the scientific configuration independently of deployment settings."""

from dataclasses import dataclass
import json
from pathlib import Path

from .artifacts import canonical_bytes, digest
from .records import Record


@dataclass(frozen=True)
class Config:
    scientific: Record
    deployment: Record
    schema_version: int = 1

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
    if type(scientific.get("root_seed")) is not int or scientific["root_seed"] < 0:
        raise ValueError("root_seed must be a nonnegative integer")
    canonical_bytes(raw)
    return Config(scientific, deployment)
