from pathlib import Path

import pytest

from geocera.config import load_config
from geocera.data.inventory import Inventory
from geocera.data.split import make_split, split_counts
from geocera.data.slots import build_slots


@pytest.mark.parametrize("count, expected", [(1,(1,0,0)), (2,(1,0,1)), (3,(1,1,1)),
                                             (14,(12,1,1)), (15,(11,2,2)), (106,(84,11,11)), (125,(99,13,13))])
def test_rounding_and_rare_split_counts(count, expected):
    assert split_counts(count) == expected


def inventory(sizes):
    return Inventory(
        [{"image_id": f"{class_id}-{i:03}", "class_id": class_id, "decode_status": "ok"}
         for class_id, count in enumerate(sizes) for i in range(count)],
        [{"class_id": c} for c in range(len(sizes))], [],
    )


def test_split_is_deterministic_and_sorted_before_shuffle():
    source = inventory([3, 3])
    split = make_split(source)
    assert {r["image_id"] for r in split.rows if r["split"] == "train"} == {"0-001", "1-002"}
    source.rows.reverse()
    assert make_split(source) == split
    source.rows.append(source.rows[0])
    with pytest.raises(ValueError):
        make_split(source)


def test_budget_slot_seed_and_request_balance():
    # With the specified rounding, m=126 produces 100 Train.
    split = make_split(inventory([1, 2, 15, 106, 126]))
    assert [row["budget"] for row in split.summary] == [0,4,44,16,0]
    plan = build_slots(split, load_config(Path("configs/base.json")))
    assert len(plan.rows) == 64
    assert {r["requested_condition"] for r in plan.rows if r["class_id"] == 1} == set("ABCD")
    middle = [r for r in plan.rows if r["class_id"] == 3]
    assert len({r["source_id"] for r in middle}) == 16
    assert sorted(sum(row["requested_condition"] == code for row in middle) for code in "ABCD") == [4]*4
    assert len({r["noise_seed"] for r in plan.rows}) == len(plan.rows)
    train = {r["image_id"] for r in split.rows if r["split"] == "train"}
    assert all(r["source_id"] in train for r in plan.rows)
    # Selected Medium example requires full permutation rounds plus a remainder.
    medium = build_slots(make_split(inventory([27])), load_config(Path("configs/base.json")))
    assert [sum(r["source_cycle"] == i for r in medium.rows) for i in range(5)] == [21,21,21,16,0]
