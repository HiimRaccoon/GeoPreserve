"""Worker metadata common to operations run on UIT."""

import os
import platform
import sys


def worker_metadata() -> dict:
    return {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "mig_profile": os.environ.get("GEOCERA_MIG_PROFILE"),
        "attempt": int(os.environ.get("GEOCERA_ATTEMPT", "1")),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
    }
