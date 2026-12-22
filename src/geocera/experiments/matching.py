"""Class/source/slot matching shared by comparison workflows."""


def slot_key(row):
    return row["class_id"], row["source_id"], row["slot_index"]


def intersect_slots(pools):
    if not pools:
        return set()
    iterator = iter(pools.values())
    return set(next(iterator)).intersection(*iterator)
