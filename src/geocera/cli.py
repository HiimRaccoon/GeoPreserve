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
    def ui_command(args):
        from .data.mask_dataset import command
        print_json(command(args))
    for name, help_text in (("ui-preview", "Create native-size UI masking previews"),
                            ("ui-mask-dataset", "Rebind Stage 0 to the approved masked PNG dataset")):
        ui = sub.add_parser(name, help=help_text)
        for option in ("source", "stage0", "out", "layout"):
            ui.add_argument("--" + option, type=Path, required=True)
        if name == "ui-preview":
            ui.add_argument("--image-id", action="append", required=True)
        else:
            ui.add_argument("--destination", type=Path, required=True)
            ui.add_argument("--workers", type=int, default=1)
            ui.add_argument("--apply", action="store_true")
        ui.set_defaults(handler=ui_command)
    def shared_command(args):
        import re
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
            raise ValueError("Invalid shared artifact run name")
        reuse = getattr(args, "reuse_from", None)
        if reuse is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", reuse):
            raise ValueError("Invalid shared artifact source run")
        if getattr(args, "batch_size", 1) < 1:
            raise ValueError("Batch size must be positive")
        if args.command == "score":
            from .evidence.runner import run_score
            result = run_score(args)
        elif args.command == "prototypes":
            from .shared import run_prototypes
            result = run_prototypes(args)
        elif args.command == "verify-shared":
            from .shared_report import audit_shared
            result = audit_shared(args)
        else:
            from .shared import run_p07
            result = run_p07(args)
        print_json(result)
    for name, description in {
        "segment": "GroundingDINO and SAM on unique Train slot sources",
        "depth": "Native-resolution source depth",
        "embed-train": "DINOv3 CLS features on all real Train images",
        "prototypes": "Build class prototypes and top-five confusers",
        "score": "StreetCLIP region and area-control evidence",
        "verify-shared": "Verify shared artifacts and report Stage 1-2 statistics",
    }.items():
        task = sub.add_parser(name, help=description)
        for option in ("config", "stage0", "out"):
            task.add_argument("--" + option, type=Path, required=True)
        task.add_argument("--run", default="baseline")
        if name in {"segment", "score"}:
            task.add_argument("--reuse-from")
        if name != "prototypes":
            task.add_argument("--model-lock", type=Path, required=True)
        if name == "verify-shared":
            task.add_argument("--require-slurm", action="store_true")
        elif name != "prototypes":
            for option in ("dataset", "model-index"):
                task.add_argument("--" + option, type=Path, required=True)
            task.add_argument("--shard-index", type=int, default=0)
            task.add_argument("--shards", type=int, default=1)
            task.add_argument("--batch-size", type=int, default=16)
        task.set_defaults(handler=shared_command)
    def phase5_command(args):
        if args.command == "generate":
            from .generation.runner import run
        elif args.command == "lock-pools":
            from .experiments.pools import run
        else:
            from .metrics.image import run
        print_json(run(args))

    generate = sub.add_parser("generate", help="Plan or execute generation from audited shared artifacts")
    for name in ("config", "stage0", "dataset", "shared-manifest", "model-lock", "out"):
        generate.add_argument("--" + name, type=Path, required=True)
    generate.add_argument("--shared-sha256", required=True)
    generate.add_argument("--model-index", type=Path)
    generate.add_argument("--verify-routing", type=Path)
    generate.add_argument("--phase", choices=("main", "verification"), default="main")
    generate.add_argument("--execute", action="store_true")
    generate.add_argument("--smoke", action="store_true")
    generate.add_argument("--gallery", action="store_true")
    generate.add_argument("--shard-index", type=int, default=0)
    generate.add_argument("--shards", type=int, default=1)
    generate.set_defaults(handler=phase5_command)

    pools = sub.add_parser("lock-pools", help="Verify generation records and lock the RQ1/RQ2 manifests")
    for name in ("stage0", "generation", "out"):
        pools.add_argument("--" + name, type=Path, required=True)
    pools.add_argument("--budget-decision", type=Path)
    pools.add_argument("--audit-only", action="store_true")
    pools.set_defaults(handler=phase5_command)

    for name in ("image-metrics", "diagnostics"):
        metrics = sub.add_parser(name, help="Evaluate a locked augmentation pool")
        for option in ("config", "stage0", "dataset", "shared-manifest", "model-lock", "pool-dir", "out"):
            metrics.add_argument("--" + option, type=Path, required=True)
        metrics.add_argument("--shared-sha256", required=True)
        metrics.add_argument("--model-index", type=Path)
        metrics.add_argument("--torch-index", type=Path)
        metrics.add_argument("--rq", choices=("RQ1", "RQ2"), required=True)
        metrics.add_argument("--shard-index", type=int, default=0)
        metrics.add_argument("--shards", type=int, default=1)
        metrics.add_argument("--aggregate", action="store_true")
        metrics.set_defaults(handler=phase5_command)
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"geocera: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
