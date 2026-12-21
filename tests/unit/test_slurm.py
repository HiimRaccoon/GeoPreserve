from dataclasses import replace
from pathlib import Path

import pytest

from geocera.uit.registry import JobRegistry
from geocera.uit.slurm import (
    JobRequest, JobStatus, Scheduler as SlurmScheduler, SubmissionUncertain,
    parse_accounting, render_job, submit_once,
)


def request(tmp_path):
    return JobRequest("smoke", "abc", "revision", {"split":"xyz"}, ("python", "a folder/smoke.py"),
                      tmp_path, tmp_path / "logs", "uit", "normal", "mig2-35",
                      "gpu:2g.35gb:1", 2, 8192, 3600, 7200)


class Scheduler:
    def __init__(self):
        self.calls = 0
        self.jobs = {}
        self.visible = True

    def lookup(self, token):
        return self.jobs.get(token) if self.visible else None

    def status(self, job_id):
        return JobStatus(job_id, "UNKNOWN")

    def submit(self, script, token):
        self.calls += 1
        self.jobs[token] = "17"
        raise SubmissionUncertain("response lost")


def test_time_qos_and_gpu_validation(tmp_path):
    job = request(tmp_path)
    assert "'a folder/smoke.py'" in render_job(job)
    assert "#SBATCH --time=01:00:00" in render_job(job)
    assert "#SBATCH --gres=" not in render_job(replace(job, gres=""))
    assert "#SBATCH --nodelist=worker01" in render_job(replace(job, node="worker01"))
    for invalid in (replace(job, seconds=7201), replace(job, seconds=259201, qos_limit=259202),
                    replace(job, gres="gpu:1g.18gb:1")):
        with pytest.raises(ValueError):
            render_job(invalid)


def test_lost_response_and_unknown_scheduler_never_duplicate(tmp_path):
    job = request(tmp_path)
    scheduler = Scheduler()
    registry = JobRegistry(tmp_path / "registry.sqlite")
    scheduler.visible = False
    with pytest.raises(SubmissionUncertain):
        submit_once(job, scheduler, registry)
    with pytest.raises(SubmissionUncertain):
        submit_once(job, scheduler, registry)
    assert scheduler.calls == 1
    scheduler.visible = True
    assert submit_once(job, scheduler, registry).job_id == "17"
    assert submit_once(job, scheduler, registry).job_id == "17"
    assert scheduler.calls == 1
    assert replace(job, input_hashes={"split":"new"}).token != job.token


@pytest.mark.parametrize("field", ["cpus", "argv", "log_dir", "node", "dependencies"])
def test_same_token_rejects_a_different_submission(tmp_path, field):
    job = request(tmp_path)
    replacement = {"cpus": 3, "argv": ("python", "other.py"), "log_dir": tmp_path / "elsewhere",
                   "node": "node01", "dependencies": ("16",)}
    changed = replace(job, **{field: replacement[field]})
    assert changed.token == job.token
    scheduler = Scheduler()
    registry = JobRegistry(tmp_path / "registry.sqlite")
    assert submit_once(job, scheduler, registry).job_id == "17"
    with pytest.raises(ValueError, match="conflict"):
        submit_once(changed, scheduler, registry)
    assert scheduler.calls == 1


def test_accounting_excludes_job_steps_and_reports_unknown():
    rows = "17.batch|COMPLETED|120|gres/gpu=1|0:0\n17|OUT_OF_MEMORY|123|gres/gpu=1|0:125\n"
    assert parse_accounting("17", rows) == JobStatus("17", "OUT_OF_MEMORY", elapsed_seconds=123,
                                                     allocated_devices=1, exit_code="0:125")
    assert parse_accounting("18", rows).state == "UNKNOWN"


def test_lookup_failure_before_sbatch_allows_retry(tmp_path):
    class Transient(Scheduler):
        unavailable = True

        def lookup(self, token):
            if self.unavailable:
                raise RuntimeError("accounting unavailable before submit")
            return super().lookup(token)

    scheduler = Transient()
    registry = JobRegistry(tmp_path / "registry.sqlite")
    with pytest.raises(RuntimeError, match="before submit"):
        submit_once(request(tmp_path), scheduler, registry)
    scheduler.unavailable = False
    assert submit_once(request(tmp_path), scheduler, registry).job_id == "17"
    assert scheduler.calls == 1


def test_status_queries_accounting_after_job_leaves_queue():
    class Completed(SlurmScheduler):
        def run(self, *argv, **kwargs):
            if argv[0] == "squeue":
                raise RuntimeError("squeue: error: Invalid job id specified")
            return "17|COMPLETED|123|gres/gpu=1|0:0\n"

    assert Completed().status("17").state == "COMPLETED"
