"""Verify the qualitative bundle and build its gallery and numeric reports."""

import argparse
from collections import Counter
import csv
import hashlib
from html import escape
import json
from math import isfinite
from pathlib import Path
import shutil
from statistics import mean, stdev

from PIL import Image, ImageDraw

METRICS = (
    "lpips_original_T", "lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3",
    "dino_cosine", "depth_consistency", "keep_pixel_error", "K", "L", "R",
)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify(source, conditions):
    manifest = source / "sample.jsonl"
    lock = json.loads((source / "sample.jsonl.complete.json").read_text(encoding="utf-8"))
    sample_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    sample = read_lines(manifest)
    if sample_hash != lock["sha256"] or lock["status"] != "complete":
        raise ValueError("Qualitative sample checksum differs")
    quotas = Counter((row["executed_condition"], row["group"]) for row in sample)
    if (len({row["source_id"] for row in sample}) != 40
            or quotas != Counter({(c, g): 5 for c in "ABCD" for g in ("Tail", "Medium")})):
        raise ValueError("Unexpected qualitative sample size or quota")
    rows = []
    keys = ("sample_id", "group", "slot_id", "source_id", "class_id", "requested_condition",
            "executed_condition", "gain", "noise_seed", "context_proxy")
    for route in sample:
        if route["executed_condition"] not in conditions:
            continue
        key = route["sample_id"]
        row = json.loads((source / f"{key}.json").read_text(encoding="utf-8"))
        if any(row[k] != route[k] for k in keys) or row["sample_sha256"] != sample_hash:
            raise ValueError(f"Gallery sample identity differs: {key}")
        if row["keep_pixel_error"] or abs(sum(row[k] for k in "KLR") - 1) > 1e-12:
            raise ValueError(f"Bad Keep error or K/L/R partition: {key}")
        if (row["width"], row["height"]) not in {(1536, 662), (1030, 703)}:
            raise ValueError(f"Unexpected native dimensions: {key}")
        if any(not isfinite(row[m]) for m in METRICS if row[m] is not None):
            raise ValueError(f"Nonfinite metric: {key}")
        if any(row[m] is None for m in METRICS if m != "depth_consistency"):
            raise ValueError(f"Missing required metric: {key}")
        with Image.open(source / f"{key}.jpg") as panel:
            if panel.size != (1440, 784):
                raise ValueError(f"Unexpected sheet dimensions: {key}")
            panel.verify()
        rows.append(row)
    return rows, sample_hash


def contacts(source, rows, output):
    """Create two 5-sample contact sheets per code for direct reviewer inspection."""
    output.mkdir(parents=True, exist_ok=True)
    labels = ("Original", "Permission", "Depth", "T", "Proposal", "B3")
    for offset in range(0, len(rows), 5):
        batch = rows[offset:offset + 5]
        if not batch:
            continue
        sheet = Image.new("RGB", (1500, 176 * len(batch)), "#162334")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            y = index * 176
            draw.text((10, y + 4), f'{row["sample_id"]}  {row["source_id"]}  {row["group"]}',
                      fill="white")
            width, height = row["width"], row["height"]
            fit = min(456 / width, 335 / height)
            width, height = round(width * fit), round(height * fit)
            with Image.open(source / f'{row["sample_id"]}.jpg') as board:
                for col, label in enumerate(labels):
                    board_x = (col % 3) * 480 + (480 - width) // 2
                    board_y = 59 + (col // 3) * 368
                    panel = board.crop((board_x, board_y, board_x + width, board_y + height))
                    panel.thumbnail((242, 131), Image.Resampling.LANCZOS)
                    draw.text((250 * col + 4, y + 21), label, fill="white")
                    sheet.paste(panel, (250 * col + (250 - panel.width) // 2, y + 37))
        sheet.save(output / f'{batch[0]["sample_id"]}-{batch[-1]["sample_id"]}.jpg', quality=91, subsampling=0)


def publish(source, rows, checksum, output):
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "sample.jsonl", output / "sample.jsonl")
    flat = []
    cards = []
    notes_path = output / "visual-review.csv"
    notes = {}
    if notes_path.exists():
        with notes_path.open(encoding="utf-8", newline="") as stream:
            notes = {row["sample_id"]: row["observation"] for row in csv.DictReader(stream)}
        if set(notes) != {row["sample_id"] for row in rows}:
            raise ValueError("Direct inspection notes must cover every exported sample")
    for row in rows:
        name = row["sample_id"]
        shutil.copyfile(source / f"{name}.jpg", output / f"{name}.jpg")
        flat.append({key: val for key, val in row.items() if key not in {"grid", "road"}})
        note = f'<p>{escape(notes[name])}</p>' if name in notes else ""
        cards.append(f'<article id="{name}"><h2>{name} · {escape(row["source_id"])} · {row["group"]}</h2>'
                     f'<a href="{name}.jpg"><img src="{name}.jpg" alt="Sáu ảnh đối chiếu cho {name}" loading="lazy"></a>'
                     f'{note}</article>')
    (output / "observations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True)
                                                     + "\n" for row in rows), encoding="utf-8")
    with (output / "per-slot.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    summary = []
    for code in "ABCD":
        subset = [r for r in rows if r["executed_condition"] == code]
        for metric in METRICS:
            values = [r[metric] for r in subset if r[metric] is not None]
            summary.append({"condition": code, "metric": metric, "n": len(values),
                            "mean": mean(values) if values else None,
                            "sd": stdev(values) if len(values) > 1 else None,
                            "min": min(values) if values else None, "max": max(values) if values else None})
    with (output / "by-condition.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    html = """<!doctype html>
<html lang="vi">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoCERA · Chẩn đoán ảnh B3</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101a28;color:#ecf3ff;font:16px/1.5 system-ui,sans-serif}
main{max-width:1470px;margin:auto;padding:24px}h1{margin:0;font-size:clamp(1.7rem,4vw,2.7rem)}
a{color:#95d8ff}a:focus-visible{outline:3px solid #95d8ff}nav{margin:15px 0}
nav a{padding:7px 13px;border:1px solid #52677a;border-radius:6px;margin-right:7px}
article{margin:18px 0;background:#162334;border:1px solid #36485d;border-radius:8px;overflow:hidden}
article h2{font-size:1em;margin:12px 14px}article p{color:#ccdaea;margin:8px 14px 14px}
img{width:100%;display:block}header p{color:#ccdaea}
</style></head>
<body><main><header><h1>GeoCERA · Chẩn đoán ảnh B3</h1>
<p>40 nguồn Train · A âm u · B mưa · C chạng vạng · D đêm</p>
<p><a href="README.md">Báo cáo</a> · <a href="by-condition.csv">Metric theo mã</a> · <a href="per-slot.csv">Metric từng slot</a></p>
<nav><a href="#A01">A</a> <a href="#B01">B</a> <a href="#C01">C</a> <a href="#D01">D</a></nav>
</header>
""" + "\n".join(cards) + "\n</main></body></html>\n"
    (output / "index.html").write_text(html, encoding="utf-8")
    print(f"Verified and published {len(rows)} six-panel sheets; sample SHA-256 {checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--contacts", type=Path)
    parser.add_argument("--condition", choices=list("ABCD"))
    args = parser.parse_args()
    rows, checksum = verify(args.source, args.condition or "ABCD")
    if args.contacts:
        contacts(args.source, rows, args.contacts)
    if not args.condition:
        publish(args.source, rows, checksum, args.output)


if __name__ == "__main__":
    main()
