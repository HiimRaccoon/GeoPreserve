"""Measured stage cost, published once for each execution attempt."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from time import monotonic
from uuid import uuid4

from .artifacts import atomic_write, canonical_bytes
from .records import RunContext


def _noop():
    pass


@dataclass(frozen=True)
class DeviceProbe:
    kind: str
    clock: Callable[[], float] = monotonic
    synchronize: Callable[[], None] = _noop
    reset_peaks: Callable[[], None] = _noop
    peak_readings: Callable[[], list[tuple[int, int]] | None] = _noop
    name: str | None = None
    count: int | None = None
    mig_profile: str | None = None


def cuda_probe(torch, mig_profile: str | None = None) -> DeviceProbe:
    count = torch.cuda.device_count()
    devices = range(count)

    def synchronize():
        for device in devices:
            torch.cuda.synchronize(device)

    def reset():
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)

    def peaks():
        return [(torch.cuda.max_memory_allocated(d), torch.cuda.max_memory_reserved(d))
                for d in devices]

    return DeviceProbe("cuda", monotonic, synchronize, reset, peaks,
                       torch.cuda.get_device_name() if count else None, count, mig_profile)


def summarize_peaks(peaks) -> tuple[int | None, int | None]:
    readings = tuple(peaks)
    return tuple(max((row[index] for row in readings if row[index] is not None), default=None)
                 for index in (0, 1))


@dataclass(frozen=True)
class CostEvent:
    event_id: str
    stage: str
    parent_event: str | None
    status: str
    start: str
    end: str
    wall_seconds: float
    compute_seconds: float | None
    model_load_seconds: float | None
    io_seconds: float | None
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    per_device_peaks: list[tuple[int, int]] | None
    vram_reason: str | None
    device_kind: str
    device_model: str | None
    device_count: int | None
    mig_profile: str | None
    counts: dict[str, int]
    allocated_gpu_seconds: float | None = None
    allocation_reason: str = "allocation_accounting_required"


class CostRecorder:
    def __init__(self, context: RunContext, stage: str, device: DeviceProbe, parent_event: str | None):
        self.context = context
        self.stage = stage
        self.device = device
        self.parent_event = parent_event
        self.event_id = uuid4().hex
        self.start = datetime.now(timezone.utc).isoformat()
        self.wall_start = device.clock()
        self.durations: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.event: CostEvent | None = None

    def add_counts(self, **counts: int) -> None:
        for name, count in counts.items():
            self.counts[name] = self.counts.get(name, 0) + count

    @contextmanager
    def segment(self, kind: str) -> Iterator[None]:
        if kind not in {"compute", "model_load", "io"}:
            raise ValueError(f"Unknown measurement segment: {kind}")
        if kind == "compute":
            self.device.synchronize()
        start = self.device.clock()
        try:
            yield
        finally:
            if kind == "compute":
                self.device.synchronize()
            self.durations[kind] = self.durations.get(kind, 0.0) + self.device.clock() - start

    def finish(self, status: str) -> CostEvent:
        if self.event is not None:
            return self.event
        wall = self.device.clock() - self.wall_start
        try:
            peaks = self.device.peak_readings() if self.device.kind != "cpu" else None
        except (RuntimeError, OSError):
            peaks = None
        allocated, reserved = summarize_peaks(peaks or [])
        reason = None
        if allocated is None or reserved is None:
            reason = "not_applicable" if self.device.kind == "cpu" else "telemetry_unavailable"
        event = CostEvent(
            self.event_id, self.stage, self.parent_event, status, self.start,
            datetime.now(timezone.utc).isoformat(), wall, self.durations.get("compute"),
            self.durations.get("model_load"), self.durations.get("io"), allocated, reserved,
            peaks, reason, self.device.kind, self.device.name, self.device.count,
            self.device.mig_profile, dict(self.counts),
        )
        context = asdict(self.context)
        context.pop("output_root")
        atomic_write(self.context.output_root / f"{event.event_id}.json",
                     [canonical_bytes({**context, **asdict(event)}) + b"\n"])
        self.event = event
        return event


@contextmanager
def measure_stage(context: RunContext, stage: str, device: DeviceProbe,
                  parent_event: str | None = None) -> Iterator[CostRecorder]:
    recorder = CostRecorder(context, stage, device, parent_event)
    try:
        if device.kind != "cpu":
            device.synchronize()
            device.reset_peaks()
        yield recorder
    except BaseException:
        recorder.finish("failed")
        raise
    else:
        recorder.finish("complete")
