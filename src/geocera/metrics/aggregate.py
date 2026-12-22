"""Class-balanced summaries with an additional source mean for intra-source LPIPS."""

from collections import defaultdict
from statistics import mean


def aggregate(records, coverage):
    groups = defaultdict(list)
    for row in records:
        key = (row["scope"], row["method"], row["group"], row["metric"])
        groups[key].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        scope, method, group, metric = key
        units = defaultdict(list)
        valid = [row for row in rows if row["value"] is not None]
        for row in valid:
            unit = row["source_id"] if metric == "intra_source_lpips" else None
            units[row["class_id"], unit].append(row["value"])
        classes = defaultdict(list)
        for (class_id, _), values in units.items():
            classes[class_id].append(mean(values))
        output.append({"scope": scope, "method": method, "group": group, "metric": metric,
                       "value": mean(mean(values) for values in classes.values()) if classes else None,
                       "na_reason": None if classes else "no_valid_observations",
                       "valid_observations": len(valid), "valid_classes": len(classes),
                       "valid_sources": len({r["source_id"] for r in valid if r["source_id"]}),
                       **coverage.get((scope, method, group), {})})
        if metric == "keep_pixel_error":
            output[-1].update(
                max_pixel_error=max((row["value"] for row in valid), default=None),
                image_error_rate=mean(row["value"] > 0 for row in valid) if valid else None,
                mean_keep_fraction=mean(row["keep_fraction"] for row in valid) if valid else None,
            )
    return output
