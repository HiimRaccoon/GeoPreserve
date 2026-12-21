import json

import pytest

from geocera.records import RunContext
from geocera.telemetry import DeviceProbe, measure_stage, summarize_peaks


def test_gpu_compute_sync_peak_and_failed_attempt(tmp_path):
    calls = []
    clock = iter([10, 11, 14, 16])
    probe = DeviceProbe("cuda", lambda: next(clock), lambda: calls.append("sync"),
                        lambda: calls.append("reset"), lambda: [(2 * 2**30, 3 * 2**30)])
    context = RunContext("one", "smoke", tmp_path, attempt=2, job_id="15")
    with pytest.raises(RuntimeError, match="broken"):
        with measure_stage(context, "generate", probe, parent_event="allocation") as stage:
            with stage.segment("compute"):
                stage.add_counts(attempted=1)
                raise RuntimeError("broken")
    event = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert calls == ["sync", "reset", "sync", "sync"]
    assert event["status"] == "failed"
    assert event["compute_seconds"] == 3
    assert event["wall_seconds"] == 6
    assert event["model_load_seconds"] is None
    assert event["io_seconds"] is None
    assert event["parent_event"] == "allocation"
    assert event["attempt"] == 2
    assert event["counts"] == {"attempted": 1}
    assert summarize_peaks([(None, None), (2, 3), (3, 2)]) == (3, 3)


def test_missing_gpu_telemetry_is_not_cpu_na(tmp_path):
    probes = [DeviceProbe("cpu"), DeviceProbe("cuda")]
    for index, probe in enumerate(probes):
        with measure_stage(RunContext(str(index), "local", tmp_path), "config", probe) as stage:
            event = stage.finish("complete")
        assert event.peak_allocated_bytes is None
        assert event.vram_reason == ("not_applicable" if index == 0 else "telemetry_unavailable")
