import numpy as np
import pytest

from geocera.shared_report import summarize_cost, validate_raw_regions


def test_shared_cost_deduplicates_allocations_and_does_not_sum_peaks():
    events = [
        {"stage": "segment", "job_id": "4", "status":"complete", "wall_seconds": 11,
         "compute_seconds": 9, "model_load_seconds": 1, "io_seconds": None,
         "peak_allocated_bytes": 2, "peak_reserved_bytes": 3,
         "counts": {"computed": 2, "cache_hits": 1}},
        {"stage": "depth", "job_id": "4", "status":"complete", "wall_seconds": 21,
         "compute_seconds": 18, "model_load_seconds": 1, "io_seconds": 2,
         "peak_allocated_bytes": 2, "peak_reserved_bytes": 5, "counts": {"computed": 3}},
        {"stage": "depth", "job_id": "5", "status":"failed", "wall_seconds": 2,
         "compute_seconds": None, "model_load_seconds": 1, "io_seconds": None,
         "peak_allocated_bytes": 1, "peak_reserved_bytes": 1, "counts": {}},
    ]
    accounting = "4|35|gres/gpu=1,gres/gpu:1g.18gb=1|COMPLETED\n4.batch|35|gres/gpu=1|COMPLETED\n5|3|gres/gpu=1,gres/gpu:1g.18gb=1|FAILED\n6|4|cpu=1|COMPLETED\n"
    cost = summarize_cost(events, {"4", "5", "6", "7"}, accounting)
    assert cost["allocated_device_seconds"] == 38
    assert cost["by_profile_device_seconds"] == {"1g.18gb": 38}
    assert cost["unavailable_allocations"] == ["7"]
    assert cost["stages"]["depth"]["peak_reserved_bytes"] == 5
    assert cost["stages"]["depth"]["measured_compute_seconds"] == 18
    assert cost["stages"]["depth"]["attempts"] == 2


def test_raw_regions_require_matching_config_and_native_mask_areas():
    source = np.zeros((6, 8), bool)
    source[:2] = True
    region = {"region_id": "r0", "area_fraction": 1/3, "variant_index": 1, "controls": []}
    metadata = {"config_hash": "current", "shape": [6, 8], "regions": [region]}
    values = {"masks": np.packbits(source.reshape(1, -1), axis=1), "cosines": np.zeros((2, 124))}
    validate_raw_regions(metadata, values, (6, 8), {"current"}, 124)
    with pytest.raises(ValueError, match="configuration"):
        validate_raw_regions(metadata, values, (6, 8), {"old"}, 124)
    values["masks"][0, 0] = 0
    with pytest.raises(ValueError, match="area"):
        validate_raw_regions(metadata, values, (6, 8), {"current"}, 124)
