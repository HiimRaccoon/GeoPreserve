import numpy as np
import pytest

from geocera import shared_report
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


def test_permission_disagreement_counts_regions_once_and_uses_final_permissions():
    same = {"B1": "inpaint", "B2": "light_only", "B3": "light_only"}
    different = {"B1": "inpaint", "B2": "light_only", "B3": "keep"}
    reverse = {"B1": "inpaint", "B2": "keep", "B3": "light_only"}
    regions = [
        ("Tail", "road", {"A": same, "B": different, "C": different, "D": same}),
        ("Tail", "road", {condition: same for condition in "ABCD"}),
        ("Tail", "tree", {"A": reverse, "B": same, "C": same, "D": same}),
        ("Medium", "road", {"A": different, "B": same, "C": different, "D": different}),
    ]
    stats = shared_report.summarize_permission_disagreements(regions)
    assert stats["overall"] == {"different": 3, "regions": 4, "rate": .75}
    tail, medium = (stats["by_group"][group] for group in ("Tail", "Medium"))
    assert tail["any_condition"] == {"different": 2, "regions": 3, "rate": 2 / 3}
    assert tail["by_condition"]["B"]["total"] == {"different": 1, "regions": 3, "rate": 1 / 3}
    assert tail["by_condition"]["B"]["by_label"]["road"] == {"different": 1, "regions": 2, "rate": .5}
    assert tail["by_condition"]["B"]["by_label"]["tree"] == {"different": 0, "regions": 1, "rate": 0.0}
    assert medium["by_condition"]["D"]["by_label"]["road"] == {"different": 1, "regions": 1, "rate": 1.0}
    assert medium["by_condition"]["D"]["by_label"]["tree"] == {"different": 0, "regions": 0, "rate": None}


def test_permission_disagreement_is_na_without_any_regions():
    stats = shared_report.summarize_permission_disagreements([])
    empty = {"different": 0, "regions": 0, "rate": None}
    assert stats["overall"] == empty
    assert set(stats["by_group"]) == {"Tail", "Medium"}
    assert stats["by_group"]["Tail"]["by_condition"]["A"]["total"] == empty
