from geocera.experiments.pools import intersect_slots, unique_outputs


def test_duplicates_are_independent_of_worker_completion_order():
    first, duplicate, real = [
        {"class_id": 1, "source_id": "source", "slot_index": i, "slot_id": f"1:{i}",
         "output_pixel_hash": h} for i, h in enumerate(("one", "one", "real"))
    ]
    outputs = [first, duplicate, real]
    accepted, rejected = unique_outputs(outputs, {"real": "real:source"})
    assert unique_outputs(outputs[::-1], {"real": "real:source"}) == (accepted, rejected)
    assert list(accepted) == [(1, "source", 0)]
    assert list(rejected.values()) == ["1:0", "real:source"]


def test_intersection_compares_full_class_source_slot_key():
    a, b, c = [(1, source, index) for source, index in [("x", 0), ("x", 1), ("y", 0)]]
    assert intersect_slots({"B1": {a, b}, "B2": {b, c}}) == {b}
    assert intersect_slots({"B1": {a}, "B2": {c}}) == set()
