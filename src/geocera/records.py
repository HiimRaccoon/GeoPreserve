"""Versioned records shared by pipeline stages."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

type Record = dict[str, Any]


@dataclass(frozen=True)
class ArtifactMeta:
    artifact_type: str
    run_id: str
    config_hash: str
    input_hashes: dict[str, str]
    schema_version: int = 1


@dataclass(frozen=True)
class ArtifactRef:
    path: Path
    sha256: str
    metadata: ArtifactMeta


@dataclass(frozen=True)
class RunContext:
    run_id: str
    phase: str
    output_root: Path
    attempt: int = 1
    method: str | None = None
    candidate: str | None = None
    shard: str | None = None
    job_id: str | None = None
    config_hash: str | None = None
    input_hashes: dict[str, str] | None = None
