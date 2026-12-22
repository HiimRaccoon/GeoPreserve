from types import SimpleNamespace

import numpy as np

from geocera.metrics import diagnostics


def test_diagnostics_matches_executed_condition_and_gain_with_no_route_filter(monkeypatch):
    monkeypatch.setattr(diagnostics, "blob_for", lambda *args: (None, {"flags": {"top1": 9}}, None))
    monkeypatch.setattr(diagnostics, "read_permissions",
                        lambda row: np.array([[0, 1 if row["route"] == "diffusion" else 0]]))
    data = SimpleNamespace(shared_root=None, stages={"score": {"s": {}}})
    methods = ("B1", "B2", "B3")
    pools = {}
    for index, method in enumerate(methods):
        pools[method] = [
            {"class_id": 1, "source_id": "s", "slot_index": slot, "group": "Tail",
             "requested_condition": "B", "executed_condition": "C" if slot != 2 else "A",
             "gain": .42 if slot == 0 or index == 0 else (.44 if slot == 1 else None),
             "route": "exposure_only" if index == 0 else "diffusion"}
            for slot in range(3)
        ]
    reports = diagnostics.diagnostics(data, pools)
    summary, = [r for r in reports if r["methods"] == list(methods) and r["group"] == "All"
                and r["scope"] == "condition_gain_matched"]
    assert summary["slots"] == 1 and summary["total_slots"] == 3
    assert summary["changed_pixel_fraction"] == .5
