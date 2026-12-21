"""Read-only checks on UIT before provisioning a GeoCERA environment."""

from pathlib import Path
import os
import shutil
import subprocess


def observe(argv: list[str]) -> dict:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "error": str(exc)}


def preflight(dataset: Path, project: Path, conda: Path) -> dict:
    ancestor = project
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    readable = dataset.is_dir() and os.access(dataset, os.R_OK | os.X_OK)
    entries = []
    if readable:
        with os.scandir(dataset) as listing:
            entries = sorted((entry.name, entry.is_dir()) for entry in listing)
    return {
        "dataset_readable": readable,
        "dataset_entries": entries,
        "project_exists": project.exists(),
        "project_parent_writable": os.access(ancestor, os.W_OK | os.X_OK),
        "bytes_free": shutil.disk_usage(ancestor).free,
        "inode_info": observe(["df", "-i", str(ancestor)]),
        "conda": observe([str(conda), "--version"]),
        "slurm": observe(["scontrol", "show", "partition", "normal"]),
        "association": observe(["sacctmgr", "-nP", "show", "assoc", "where",
                                f"user={os.environ.get('USER', '')}", "account=uit",
                                "format=Account,Partition,QOS,GrpJobs,MaxJobs,MaxSubmitJobs"]),
        "qos": observe(["sacctmgr", "-nP", "show", "qos",
                        "format=Name,MaxWall,GrpJobs,MaxJobsPU,MaxSubmitJobsPU"]),
        "driver": observe(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
    }
