"""Command-line interface. GPU imports are local to GPU commands."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

from .artifacts import canonical_bytes
from .config import load_config
from .records import RunContext
from .telemetry import DeviceProbe, measure_stage


def print_json(value: object) -> None:
    sys.stdout.buffer.write(canonical_bytes(value) + b"\n")


def config_command(args: argparse.Namespace) -> None:
    if args.cost_dir is None:
        config = load_config(args.config)
    else:
        context = RunContext("config", "local", args.cost_dir, attempt=args.attempt)
        with measure_stage(context, "config", DeviceProbe("cpu")):
            config = load_config(args.config)
    print_json({**asdict(config), "fingerprint": config.fingerprint})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geocera")
    sub = parser.add_subparsers(dest="command", required=True)
    config = sub.add_parser("config", help="Validate and resolve the configuration")
    config.add_argument("--config", type=Path, required=True)
    config.add_argument("--cost-dir", type=Path)
    config.add_argument("--attempt", type=int, default=1)
    config.set_defaults(handler=config_command)
    from .uit import preflight, slurm
    from .uit.registry import JobRegistry
    submit = sub.add_parser("submit", help="Validate or submit a Slurm allocation")
    submit.add_argument("--request", type=Path, required=True)
    submit.add_argument("--registry", type=Path, required=True)
    submit.add_argument("--dry-run", action="store_true")
    def run_submit(args):
        job = slurm.JobRequest.read(args.request)
        if args.dry_run:
            print(slurm.render_job(job), end="")
        else:
            print_json(asdict(slurm.submit_once(job, slurm.Scheduler(), JobRegistry(args.registry))))
    submit.set_defaults(handler=run_submit)
    status = sub.add_parser("status", help="Query Slurm queue and accounting")
    status.add_argument("job_id")
    status.set_defaults(handler=lambda args: print_json(asdict(slurm.Scheduler().status(args.job_id))))
    pre = sub.add_parser("preflight", help="Inspect UIT paths and Slurm before setup")
    for option in ("dataset", "project", "conda"):
        pre.add_argument("--" + option, type=Path, required=True)
    pre.set_defaults(handler=lambda args: print_json(preflight.preflight(args.dataset, args.project, args.conda)))
    def cache_command(args):
        from .models.registry import load_models, warm_cache
        config = load_config(args.config)
        for name in args.names:
            if name not in config.scientific["models"]:
                raise ValueError(f"Unknown model: {name}")
        if args.command == "models-cache":
            result = warm_cache(config, args.index, args.names, model_lock=args.lock, bootstrap=args.bootstrap)
            print_json({name: {k: v for k, v in result[name].items() if k not in {"path", "files"}}
                        for name in args.names})
            if any(result[name]["status"] != "ready" for name in args.names):
                raise RuntimeError("Some model snapshots could not be prepared")
        else:
            print_json(load_models(config, args.names, args.index, model_lock=args.lock).revisions)
    for name, description in (
            ("models-cache", "Prepare immutable model snapshots"),
            ("verify-model-cache", "Verify pinned snapshots and checksums"),
    ):
        cache = sub.add_parser(name, help=description)
        cache.add_argument("--config", type=Path, required=True)
        cache.add_argument("--index", type=Path, required=True)
        cache.add_argument("--lock", type=Path)
        if name == "models-cache":
            cache.add_argument("--bootstrap", action="store_true", help="Resolve first-time model revisions")
        cache.add_argument("names", nargs="+")
        cache.set_defaults(handler=cache_command)
    environment = sub.add_parser("environment", help="Report the current worker environment")
    def run_environment(args):
        from .models.registry import capture_environment
        print_json(capture_environment())
    environment.set_defaults(handler=run_environment)
    local_model = sub.add_parser("register-model-snapshot", help="Index a verified local HF snapshot")
    for option in ("config", "index", "snapshot"):
        local_model.add_argument("--" + option, type=Path, required=True)
    local_model.add_argument("name")
    local_model.add_argument("--lock", type=Path)
    def run_local_model(args):
        from .models.registry import register_local_snapshot
        config = load_config(args.config)
        if args.name not in config.scientific["models"]:
            raise ValueError(f"Unknown model: {args.name}")
        row = register_local_snapshot(config, args.name, args.snapshot, args.index, model_lock=args.lock)
        print_json({key: row[key] for key in ("model_id", "revision", "files")})
    local_model.set_defaults(handler=run_local_model)
    torchvision_cache = sub.add_parser("torchvision-cache", help="Pin classifier and LPIPS weights")
    torchvision_cache.add_argument("--index", type=Path, required=True)
    torchvision_cache.add_argument("--lock", type=Path)
    torchvision_cache.add_argument("--bootstrap", action="store_true")
    def run_torchvision_cache(args):
        from .models.registry import warm_torch_cache
        print_json(warm_torch_cache(args.index, model_lock=args.lock, bootstrap=args.bootstrap))
    torchvision_cache.set_defaults(handler=run_torchvision_cache)
    inventory = sub.add_parser("inventory", help="Check and fingerprint the labeled image dataset")
    for option in ("config", "root", "labels", "out"):
        inventory.add_argument("--" + option, type=Path, required=True)
    inventory.add_argument("--cache", type=Path)
    def run_inventory(args):
        from .data.inventory import command
        print_json(command(args))
    inventory.set_defaults(handler=run_inventory)
    split = sub.add_parser("split", help="Split independent image IDs by class")
    for option in ("config", "inventory-dir", "out"):
        split.add_argument("--" + option, type=Path, required=True)
    def run_split(args):
        from .data.split import command
        print_json(command(args))
    split.set_defaults(handler=run_split)
    slots = sub.add_parser("slots", help="Plan and lock shared augmentation slots")
    for option in ("config", "split-dir", "out"):
        slots.add_argument("--" + option, type=Path, required=True)
    def run_slots(args):
        from .data.slots import command
        print_json(command(args))
    slots.set_defaults(handler=run_slots)
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"geocera: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
