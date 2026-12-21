"""Canonical serialization and atomic publication of immutable artifacts."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .records import ArtifactMeta, ArtifactRef, Record


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path: Path, chunks: Iterable[bytes]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        checksum = hashlib.sha256()
        try:
            for chunk in chunks:
                checksum.update(chunk)
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if file_checksum(temporary) != checksum.hexdigest():
            raise ValueError(f"Staged checksum mismatch: {path}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return checksum.hexdigest()


@contextmanager
def writer_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_name(path.name + ".writer-lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def marker_path(path: Path) -> Path:
    return path.with_name(path.name + ".complete.json")


def open_artifact(path: Path, expected_type: str | None = None) -> ArtifactRef:
    try:
        marker = json.loads(marker_path(path).read_bytes())
        metadata = ArtifactMeta(**marker["metadata"])
        ref = ArtifactRef(path, marker["sha256"], metadata)
        if (marker["status"] != "complete" or metadata.schema_version != 1
                or (expected_type is not None and metadata.artifact_type != expected_type)
                or file_checksum(path) != ref.sha256):
            raise ValueError("Invalid status, schema, type or checksum")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid or incomplete artifact: {path}: {exc}") from exc
    return ref


def verify_artifact(ref: ArtifactRef) -> None:
    if open_artifact(ref.path) != ref:
        raise ValueError(f"Artifact fingerprint mismatch: {ref.path}")


def read_records(ref: ArtifactRef) -> list[Record]:
    verify_artifact(ref)
    with ref.path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected object records: {ref.path}")
    return rows


def commit_artifact(path: Path, records: Iterable[Record], metadata: ArtifactMeta) -> ArtifactRef:
    if metadata.schema_version != 1:
        raise ValueError("Unsupported artifact schema")
    payload = b"".join(canonical_bytes(row) + b"\n" for row in records)
    ref = ArtifactRef(path, digest(payload), metadata)
    with writer_lock(path):
        if marker_path(path).exists():
            verify_artifact(ref)
            return ref
        atomic_write(path, [payload])
        atomic_write(marker_path(path), [canonical_bytes({
            "metadata": asdict(metadata), "sha256": ref.sha256, "status": "complete",
        }) + b"\n"])
    return ref
