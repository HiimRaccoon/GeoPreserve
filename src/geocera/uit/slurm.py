"""Validate, submit and reconcile one Slurm allocation per task token."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import re
import shlex
import subprocess
from pathlib import Path

from geocera.artifacts import canonical_bytes, digest
from .registry import JobRegistry

PROFILES = {"mig1-18": "gpu:1g.18gb:1", "mig2-35": "gpu:2g.35gb:1",
            "mig3-71": "gpu:3g.71gb:1", "mig7-141": "gpu:7g.141gb:1"}


@dataclass(frozen=True)
class JobRequest:
    task_id: str
    config_hash: str
    code_hash: str
    input_hashes: dict[str, str]
    argv: tuple[str, ...]
    work_dir: Path
    log_dir: Path
    account: str
    partition: str
    qos: str
    gres: str
    cpus: int
    memory_mib: int
    seconds: int
    qos_limit: int
    dependencies: tuple[str, ...] = ()
    attempt: int = 1
    node: str | None = None

    @property
    def token(self) -> str:
        identity = [self.task_id, self.config_hash, self.code_hash, self.input_hashes, self.attempt]
        return "gc-" + digest(canonical_bytes(identity))[:32]

    def record(self) -> dict:
        return {**asdict(self), "work_dir": str(self.work_dir), "log_dir": str(self.log_dir)}

    @classmethod
    def read(cls, path: Path):
        raw = json.loads(path.read_bytes())
        if not isinstance(raw, dict):
            raise ValueError("Job request must be an object")
        try:
            for name in ("work_dir", "log_dir"):
                raw[name] = Path(raw[name])
            return cls(**raw)
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed job request") from exc


@dataclass(frozen=True)
class JobRef:
    job_id: str
    token: str


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    state: str
    reason: str | None = None
    elapsed_seconds: int | None = None
    allocated_devices: int | None = None
    exit_code: str | None = None


def validate(job: JobRequest) -> None:
    if not all(type(value) is int and value > 0 for value in (
            job.seconds, job.qos_limit, job.cpus, job.memory_mib, job.attempt)):
        raise ValueError("Resource values and attempt must be positive integers")
    if job.seconds > min(72 * 3600, job.qos_limit):
        raise ValueError("Requested duration exceeds 72 h or the observed QoS limit")
    if job.qos not in PROFILES or (job.gres and PROFILES[job.qos] != job.gres):
        raise ValueError("QoS and GRES must name the same UIT MIG profile")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (job.account, job.partition)):
        raise ValueError("Invalid account or partition")
    if job.node is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", job.node):
        raise ValueError("Invalid Slurm worker hostname")
    if not job.argv or isinstance(job.argv, str) or any(
        not isinstance(value, str) or any(c in value for c in "\r\n\0") for value in job.argv
    ):
        raise ValueError("argv must contain valid single-line arguments")
    if any(not re.fullmatch(r"\d+", value) for value in job.dependencies):
        raise ValueError("Dependencies must be Slurm allocation IDs")
    if any(any(c in path.as_posix() for c in '\r\n\0"\\')
           for path in (job.work_dir, job.log_dir)):
        raise ValueError("Invalid Slurm work/log path")


def render_job(job: JobRequest) -> str:
    validate(job)
    hours, rest = divmod(job.seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    output = (job.log_dir / f"{job.token}-%j.log").as_posix()
    directives = [
        f"--job-name={job.token}", f"--comment={job.token}", f"--account={job.account}",
        f"--partition={job.partition}", f"--qos={job.qos}",
        f"--cpus-per-task={job.cpus}", f"--mem={job.memory_mib}M",
        f"--time={hours:02}:{minutes:02}:{seconds:02}", f'--chdir="{job.work_dir.as_posix()}"',
        f'--output="{output}"', "--export=ALL",
    ]
    if job.gres:
        directives.append(f"--gres={job.gres}")
    if job.node:
        directives.append(f"--nodelist={job.node}")
    if job.dependencies:
        directives.append("--dependency=afterok:" + ":".join(job.dependencies))
    return "\n".join(["#!/usr/bin/env bash", *("#SBATCH " + line for line in directives),
                      "set -euo pipefail", f"export GEOCERA_MIG_PROFILE={job.qos if job.gres else ''}",
                      f"export GEOCERA_ATTEMPT={job.attempt}", "exec " + shlex.join(job.argv), ""])


class SubmissionUncertain(RuntimeError):
    """A submission may have reached Slurm. Reconcile before submitting again."""


def parse_accounting(job_id: str, output: str) -> JobStatus:
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) < 5 or fields[0] != job_id:
            continue
        _, state, elapsed, tres, exit_code, *_ = fields
        allocations = dict(item.split("=", 1) for item in tres.split(",") if "=" in item)
        generic = allocations.get("gres/gpu")
        devices = int(generic) if generic and generic.isdigit() else None
        if devices is None:
            typed = [int(value) for key, value in allocations.items()
                     if key.startswith("gres/gpu:") and value.isdigit()]
            devices = sum(typed) if typed else None
        return JobStatus(job_id, state.split()[0].rstrip("+"), elapsed_seconds=int(elapsed) if elapsed.isdigit() else None,
                         allocated_devices=devices, exit_code=exit_code)
    return JobStatus(job_id, "UNKNOWN")


class Scheduler:
    @staticmethod
    def run(*argv: str, stdin: str | None = None) -> str:
        result = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(f"{argv[0]}: {result.stderr.strip()}")
        return result.stdout

    def submit(self, script: str, token: str) -> str:
        try:
            response = self.run("sbatch", "--parsable", stdin=script).strip()
            job_id = response.split(";", 1)[0]
            if re.fullmatch(r"\d+", job_id):
                return job_id
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            raise SubmissionUncertain(str(exc)) from exc
        raise SubmissionUncertain(f"Invalid sbatch response for {token}")

    def lookup(self, token: str) -> str | None:
        active = self.run("squeue", "--noheader", "--name", token, "--format", "%A")
        ids = {row.strip() for row in active.splitlines() if row.strip().isdigit()}
        if not ids:
            start = (datetime.now(timezone.utc).date() - timedelta(days=90)).isoformat()
            archived = self.run("sacct", "-n", "-X", "-P", "-S", start,
                                "--name", token, "-o", "JobIDRaw")
            ids = {row.split("|")[0].strip() for row in archived.splitlines()
                   if row.split("|")[0].strip().isdigit()}
        if len(ids) > 1:
            raise SubmissionUncertain(f"Multiple allocations recorded for {token}")
        return next(iter(ids), None)

    def status(self, job_id: str) -> JobStatus:
        if not re.fullmatch(r"\d+", job_id):
            raise ValueError("Invalid allocation ID")
        try:
            active = self.run("squeue", "-h", "-j", job_id, "-o", "%T|%R")
        except RuntimeError as exc:
            if "invalid job id" not in str(exc).lower():
                raise
            active = ""
        if active.strip():
            state, _, reason = active.splitlines()[0].partition("|")
            return JobStatus(job_id, state, reason or None)
        accounting = self.run("sacct", "-n", "-X", "-P", "-j", job_id,
                              "-o", "JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode")
        return parse_accounting(job_id, accounting)


def submit_once(request: JobRequest, scheduler: Scheduler, registry: JobRegistry) -> JobRef:
    script = render_job(request)
    token = request.token
    request.log_dir.mkdir(parents=True, exist_ok=True)
    reserved, existing = registry.reserve(token, canonical_bytes(request.record()).decode("utf-8"))
    if existing:
        return JobRef(existing, token)
    try:
        found = scheduler.lookup(token)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        if reserved:
            registry.release_unsubmitted(token)
        raise
    if found is None:
        if not reserved:
            raise SubmissionUncertain(f"Waiting for scheduler confirmation of {token}")
        try:
            found = scheduler.submit(script, token)
        except SubmissionUncertain:
            found = scheduler.lookup(token)
            if found is None:
                raise
    registry.attach(token, found)
    return JobRef(found, token)
