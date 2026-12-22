"""Render ten-panel refinement boards and summarize paired G0 differences."""

import argparse
from collections import Counter
from html import escape
from io import BytesIO
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import csv
import json

from PIL import Image, ImageDraw

from refinement_b3 import CODES, SHA, VARIANTS

MEASURES = ("lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3",
            "dino_cosine", "depth_consistency", "keep_pixel_error",
            "grid_residual_near", "grid_proposal_near", "road_R_lap", "road_R_over_T")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_sample(path):
    import hashlib

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Sample hash differs from locked baseline")
    rows = [json.loads(line) for line in data.splitlines()]
    if (len({row["source_id"] for row in rows}) != 40
            or Counter(r["executed_condition"] for r in rows) != dict.fromkeys(CODES, 10)):
        raise ValueError("Invalid sample quotas")
    return rows


def grid_average(grid, key):
    entries = [(item["edges"], item[key]) for item in grid.values() if item[key] is not None]
    return (sum(count * value for count, value in entries) / sum(count for count, _ in entries)
            if entries else None)


def scalar_values(record, variant):
    road = record["road"]["R"]
    return {
        **{metric: record[metric] for metric in MEASURES[:7] if metric != "lpips_G0_B3"},
        "lpips_G0_B3": 0 if variant == "G0" else record["lpips_G0_B3"],
        "grid_residual_near": grid_average(record["grid"], "B3_near"),
        "grid_proposal_near": grid_average(record["grid"], "proposal_near"),
        "road_R_lap": road["B3"],
        "road_R_over_T": road["B3"] / road["T"] if road["T"] else None,
    }


def render(args):
    import numpy as np

    from geocera.artifacts import atomic_write, canonical_bytes
    from geocera.generation.color import reference
    from geocera.generation.runner import LockedSources, pixel_hash, read_png

    data = LockedSources(args)
    root = args.out / "comparison"
    keys = ("sample_id", "slot_id", "source_id", "class_id", "group", "executed_condition", "gain", "noise_seed")
    for route in read_sample(args.sample):
        code, key = route["executed_condition"], route["sample_id"]
        if code != args.condition:
            continue
        base_dir = args.baseline / "run" / "B3" / key
        base = read_json(args.baseline / "gallery" / f"{key}.json")
        if any(base[k] != route[k] for k in keys):
            raise ValueError(f"Baseline metrics differ from sample: {key}")
        origin, _, _, _, ui = data.source(route["source_id"])
        shape = origin.shape[:2]
        t = reference(origin, route["gain"], ui)
        if pixel_hash(t) != base["T_pixel_hash"]:
            raise ValueError(f"Exposure T does not reproduce: {key}")
        groups = {
            "G0": {
                "proposal": read_png(base_dir / "proposal.png", shape),
                "final": read_png(base_dir / "synthetic.png", shape), "record": base,
            },
        }
        if pixel_hash(groups["G0"]["final"]) != base["output_pixel_hash"]:
            raise ValueError(f"G0 output hash differs: {key}")
        for variant in VARIANTS:
            stage = args.out / variant
            record = read_json(stage / "metrics" / f"{key}.json")
            folder = stage / "run" / "B3" / key
            if (any(record[k] != route[k] for k in keys) or record["variant"] != variant
                    or record["T_pixel_hash"] != base["T_pixel_hash"]
                    or record["G0_pixel_hash"] != base["output_pixel_hash"]
                    or record["qualitative_sample"] != SHA):
                raise ValueError(f"Paired lineage differs: {variant} {key}")
            proposal = read_png(folder / "proposal.png", shape)
            final = read_png(folder / "synthetic.png", shape)
            if pixel_hash(final) != record["output_pixel_hash"]:
                raise ValueError(f"Synthetic image hash differs: {variant} {key}")
            groups[variant] = {"proposal": proposal, "final": final, "record": record}
        names = ("G0", *VARIANTS)
        panels = [("Original", origin), *((f"{v} proposal", groups[v]["proposal"]) for v in names),
                  ("T / Exposure Only", t), *((f"{v} final", groups[v]["final"]) for v in names)]
        sheet = Image.new("RGB", (2560, 562), "#162335")
        draw = ImageDraw.Draw(sheet)
        draw.text((18, 12), f'{key} | {route["source_id"]} | {route["group"]} | '
                  f'slot {route["slot_id"]} | condition {code} | gain {route["gain"]:.2f}', fill="white")
        for idx, (label, rgb) in enumerate(panels):
            x, y = (idx % 5) * 512, 33 + (idx // 5) * 255
            draw.text((x + 10, y), label, fill="white")
            image = Image.fromarray(np.asarray(rgb))
            image.thumbnail((492, 222), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (512 - image.width) // 2, y + 22))
        with BytesIO() as buf:
            sheet.save(buf, format="JPEG", quality=94, subsampling=0, optimize=True)
            atomic_write(root / f"{key}.jpg", [buf.getvalue()])
        record = {"sample": {k: route[k] for k in keys},
                  "variants": {v: group["record"] for v, group in groups.items()}}
        atomic_write(root / f"{key}.json", [canonical_bytes(record) + b"\n"])


def stats(values):
    found = [x for x in values if x is not None]
    if not all(isfinite(x) for x in found):
        raise ValueError("Nonfinite diagnostic result")
    return {"n": len(found), "mean": mean(found) if found else None,
            "std": stdev(found) if len(found) > 1 else None}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def publish(source, output, sample):
    output.mkdir(parents=True, exist_ok=True)
    names = ("G0", *VARIANTS)
    keys = ("sample_id", "slot_id", "source_id", "group", "executed_condition")
    table, cards, records = [], [], []
    notes = {}
    if (output / "visual-review.csv").exists():
        with (output / "visual-review.csv").open(newline="", encoding="utf-8") as stream:
            notes = {r["sample_id"]: r["observation"] for r in csv.DictReader(stream)}
        if set(notes) != {r["sample_id"] for r in sample}:
            raise ValueError("Direct visual notes do not cover all forty slots")
    for row in sample:
        key = row["sample_id"]
        record = read_json(source / f"{key}.json")
        for field in keys:
            if row[field] != record["sample"][field]:
                raise ValueError(f"Sample identity differs: {key}")
        baseline = scalar_values(record["variants"]["G0"], "G0")
        for variant in names:
            scores = scalar_values(record["variants"][variant], variant)
            if scores["keep_pixel_error"] != 0:
                raise ValueError(f"Keep pixel error is nonzero on {key} {variant}")
            delta = {f"delta_{k}": v - baseline[k] if v is not None and baseline[k] is not None else None
                     for k, v in scores.items()}
            table.append({**{k: row[k] for k in keys}, "variant": variant, **scores, **delta})
        record["variants"] = {v: {**r, **scalar_values(r, v)} for v, r in record["variants"].items()}
        records.append(record)
        image = source / f"{key}.jpg"
        with Image.open(image) as sheet:
            if sheet.size != (2560, 562):
                raise ValueError(f"Unexpected board size for {key}")
            sheet.verify()
        (output / image.name).write_bytes(image.read_bytes())
        cards.append(f'<article id="{key}"><h2>{key} · {escape(row["source_id"])} · {row["group"]}</h2>'
                     f'<a href="{key}.jpg"><img src="{key}.jpg" alt="Mười panel {key}" loading="lazy"></a>'
                     + (f'<p>{escape(notes[key])}</p>' if key in notes else "") + '</article>')
    write_csv(output / "per-slot.csv", table)
    summary = []
    for code in (*CODES, "All"):
        for variant in names:
            rows = [r for r in table if (code == "All" or r["executed_condition"] == code)
                    and r["variant"] == variant]
            for metric in MEASURES:
                summary.append({"condition": code, "variant": variant, "metric": metric,
                                **stats([r[metric] for r in rows]), **{
                                    f"paired_{k}": v for k, v in stats(
                                        [r[f"delta_{metric}"] for r in rows]).items()}})
    write_csv(output / "summary.csv", summary)
    (output / "observations.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    html = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoCERA · Đối chiếu G0, G1, G2, G4</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101924;color:#ecf3ff;font:16px/1.5 system-ui,sans-serif}
main{max-width:1900px;margin:auto;padding:24px}h1{font-size:clamp(1.5rem,4vw,2.4rem);margin:0}
a{color:#a5dcff}nav{display:flex;gap:12px;margin-top:12px}nav a{padding:6px 11px;border:1px solid #53647d;border-radius:6px}
article{margin:20px 0;border:1px solid #435169;background:#182637;border-radius:8px;overflow:hidden}
article h2{font-size:1.06rem;margin:10px 14px}article p{color:#ccdaea;margin:8px 14px 15px}
img{width:100%;display:block}
</style></head><body><main><header><h1>GeoCERA · Đối chiếu G0, G1, G2, G4</h1>
<p>Hàng trên là nguồn và proposal. Hàng dưới là T và ảnh cuối.</p>
<p><a href="README.md">Báo cáo</a> · <a href="summary.csv">Metric và paired delta</a></p>
<nav><a href="#A01">A</a><a href="#B01">B</a><a href="#C01">C</a><a href="#D01">D</a></nav></header>
""" + "\n".join(cards) + "\n</main></body></html>\n"
    (output / "index.html").write_text(html, encoding="utf-8")
    print("Verified 40 paired boards and 160 metric rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "publish"))
    for name in ("sample", "out", "source", "baseline", "stage0", "dataset",
                 "config", "model-lock", "shared-manifest"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--shared-sha256")
    parser.add_argument("--condition", choices=list(CODES))
    args = parser.parse_args()
    if args.action == "render":
        render(args)
    else:
        publish(args.source, args.out, read_sample(args.sample))


if __name__ == "__main__":
    main()
