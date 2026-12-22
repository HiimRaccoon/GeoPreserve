"""Render Round-2 refinement comparison boards (G0-G4, G3, G6, G7-12/24) and publish reports."""

import argparse
from html import escape
from io import BytesIO
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import csv
import hashlib
import json
from collections import Counter

from PIL import Image, ImageDraw

CODES = "ABCD"
SHA = "ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a"
G7_SPECS = {
    "G7_G0_12": ("G0", 12),
    "G7_G0_24": ("G0", 24),
    "G7_G2_12": ("G2", 12),
    "G7_G2_24": ("G2", 24),
    "G7_G6_12": ("G6", 12),
    "G7_G6_24": ("G6", 24),
}
G7_VARIANTS = tuple(G7_SPECS)
ALL_VARIANTS = ("G0", "G1", "G2", "G3", "G4", "G6", *G7_VARIANTS)
MEASURES = ("lpips_original_B3", "lpips_T_B3", "lpips_proposal_B3", "lpips_G0_B3",
            "dino_cosine", "depth_consistency", "keep_pixel_error",
            "grid_residual_near", "grid_proposal_near", "road_R_lap", "road_R_over_T")
SEAM_CROP_W, SEAM_CROP_H = 480, 240


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_sample(path):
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


def find_r_grid_cut_center(caps, regions, masks, grid):
    """Return (cy, cx, total_r_edges, cut_points) for artificial 3x3 XAI cuts touching INPAINT."""
    import numpy as np
    from geocera.generation.policy import INPAINT

    height, width = caps.shape
    repaint = caps == INPAINT
    by_parent = {}
    for row, mask in zip(regions, masks, strict=True):
        if row.get("tile") is not None:
            pid = row["parent_region_id"]
            by_parent[pid] = mask.copy() if pid not in by_parent else (by_parent[pid] | mask)
    seeds = np.zeros((height, width), dtype=bool)
    for parent_mask in by_parent.values():
        active = repaint & parent_mask
        other = (~repaint) & parent_mask
        if not active.any() or not other.any():
            continue
        for number in range(1, grid):
            y_cut = number * height // grid
            if 0 < y_cut < height:
                seeds[y_cut - 1, :] |= active[y_cut - 1, :] & other[y_cut, :]
                seeds[y_cut, :] |= active[y_cut, :] & other[y_cut - 1, :]
            x_cut = number * width // grid
            if 0 < x_cut < width:
                seeds[:, x_cut - 1] |= active[:, x_cut - 1] & other[:, x_cut]
                seeds[:, x_cut] |= active[:, x_cut] & other[:, x_cut - 1]
    ys, xs = np.nonzero(seeds)
    if len(ys) == 0:
        return None
    cy = int(np.median(ys))
    cx = int(np.median(xs))
    return cy, cx, int(len(ys)), seeds


def _crop_box(cy, cx, height, width, cw=SEAM_CROP_W, ch=SEAM_CROP_H):
    y0 = max(0, min(height - ch, cy - ch // 2))
    x0 = max(0, min(width - cw, cx - cw // 2))
    return y0, y0 + ch, x0, x0 + cw


def render(args):
    import numpy as np
    from geocera.artifacts import atomic_write, canonical_bytes
    from geocera.generation.color import reference
    from geocera.generation.policy import permissions
    from geocera.generation.runner import LockedSources, pixel_hash, read_png

    data = LockedSources(args)
    root = args.out / "comparison"
    keys = ("sample_id", "slot_id", "source_id", "class_id", "group", "executed_condition", "gain", "noise_seed")
    grid = data.config.scientific["evidence"]["grid"]

    for route in read_sample(args.sample):
        code, key = route["executed_condition"], route["sample_id"]
        if args.condition and code != args.condition:
            continue
        base_dir = args.baseline / "run" / "B3" / key
        base = read_json(args.baseline / "gallery" / f"{key}.json")
        if any(base[k] != route[k] for k in keys):
            raise ValueError(f"Baseline metrics differ from sample: {key}")

        origin, regions, masks, protected, ui = data.source(route["source_id"])
        shape = origin.shape[:2]
        t = reference(origin, route["gain"], ui)
        if pixel_hash(t) != base["T_pixel_hash"]:
            raise ValueError(f"Exposure T does not reproduce: {key}")
        caps = permissions(regions, masks, protected, "B3", code)

        groups = {
            "G0": {
                "proposal": read_png(base_dir / "proposal.png", shape),
                "final": read_png(base_dir / "synthetic.png", shape),
                "record": base,
            },
        }
        if pixel_hash(groups["G0"]["final"]) != base["output_pixel_hash"]:
            raise ValueError(f"G0 output hash differs: {key}")

        variant_roots = {
            "G1": args.round1 / "G1",
            "G2": args.round1 / "G2",
            "G4": args.round1 / "G4",
            "G3": args.out / "G3",
            "G6": args.out / "G6",
            **{name: args.out / name for name in G7_VARIANTS},
        }
        for variant, stage in variant_roots.items():
            record = read_json(stage / "metrics" / f"{key}.json")
            folder = stage / "run" / "B3" / key
            if (any(record[k] != route[k] for k in keys) or record["variant"] != variant
                    or record["T_pixel_hash"] != base["T_pixel_hash"]
                    or record["G0_pixel_hash"] != base["output_pixel_hash"]
                    or record["qualitative_sample"] != SHA
                    or record["keep_pixel_error"] != 0):
                raise ValueError(f"Paired lineage or Keep check failed: {variant} {key}")
            final = read_png(folder / "synthetic.png", shape)
            if pixel_hash(final) != record["output_pixel_hash"]:
                raise ValueError(f"Synthetic image hash differs: {variant} {key}")
            proposal = None
            if variant in {"G1", "G2", "G3", "G4", "G6"}:
                proposal = read_png(folder / "proposal.png", shape)
            groups[variant] = {"proposal": proposal, "final": final, "record": record}

        # 4x4 board (2048 x 1080): 16 crisp panels at 492x222
        panels = [
            ("Original", origin), ("T / Exposure Only", t),
            ("G0 final (baseline)", groups["G0"]["final"]), ("G1 final (prompt)", groups["G1"]["final"]),
            ("G2 final (strength)", groups["G2"]["final"]), ("G4 final (depth)", groups["G4"]["final"]),
            ("G3 final (CFG)", groups["G3"]["final"]), ("G6 final (G1+G2)", groups["G6"]["final"]),
            ("G3 proposal", groups["G3"]["proposal"]), ("G6 proposal", groups["G6"]["proposal"]),
            ("G7-G0 (12px)", groups["G7_G0_12"]["final"]), ("G7-G0 (24px)", groups["G7_G0_24"]["final"]),
            ("G7-G2 (12px)", groups["G7_G2_12"]["final"]), ("G7-G2 (24px)", groups["G7_G2_24"]["final"]),
            ("G7-G6 (12px)", groups["G7_G6_12"]["final"]), ("G7-G6 (24px)", groups["G7_G6_24"]["final"]),
        ]
        sheet = Image.new("RGB", (2048, 1080), "#162335")
        draw = ImageDraw.Draw(sheet)
        cut_info = find_r_grid_cut_center(caps, regions, masks, grid)
        r_edges = cut_info[2] if cut_info else 0
        draw.text((18, 12), f'{key} | {route["source_id"]} | {route["group"]} | '
                  f'slot {route["slot_id"]} | cond {code} | gain {route["gain"]:.2f} | '
                  f'XAI R-grid edges: {r_edges}', fill="white")
        for idx, (label, rgb) in enumerate(panels):
            x, y = (idx % 4) * 512, 34 + (idx // 4) * 260
            draw.text((x + 10, y), label, fill="white")
            image = Image.fromarray(np.asarray(rgb))
            image.thumbnail((492, 222), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (512 - image.width) // 2, y + 22))
        with BytesIO() as buf:
            sheet.save(buf, format="JPEG", quality=92, subsampling=0, optimize=True)
            atomic_write(root / f"{key}.jpg", [buf.getvalue()])

        # Native 1:1 close-up board for slots with artificial 3x3 XAI grid cuts in INPAINT
        has_seam_board = False
        if cut_info is not None:
            cy, cx, r_edges, seeds = cut_info
            y0, y1, x0, x1 = _crop_box(cy, cx, shape[0], shape[1])
            palette = np.array([[235, 72, 83], [250, 212, 61], [34, 206, 124]], dtype=np.uint8)
            overlay = np.rint(origin * .55 + palette[caps] * .45).astype(np.uint8)
            overlay[seeds] = np.array([255, 255, 255], dtype=np.uint8)
            seam_panels = [
                ("G0 (3px base)", groups["G0"]["final"][y0:y1, x0:x1]),
                ("G7-G0 (12px)", groups["G7_G0_12"]["final"][y0:y1, x0:x1]),
                ("G7-G0 (24px)", groups["G7_G0_24"]["final"][y0:y1, x0:x1]),
                ("Permissions K/L/R + R-cut (white)", overlay[y0:y1, x0:x1]),
                ("G2 (3px base)", groups["G2"]["final"][y0:y1, x0:x1]),
                ("G7-G2 (12px)", groups["G7_G2_12"]["final"][y0:y1, x0:x1]),
                ("G7-G2 (24px)", groups["G7_G2_24"]["final"][y0:y1, x0:x1]),
                ("G2 proposal", groups["G2"]["proposal"][y0:y1, x0:x1]),
                ("G6 (3px base)", groups["G6"]["final"][y0:y1, x0:x1]),
                ("G7-G6 (12px)", groups["G7_G6_12"]["final"][y0:y1, x0:x1]),
                ("G7-G6 (24px)", groups["G7_G6_24"]["final"][y0:y1, x0:x1]),
                ("G6 proposal", groups["G6"]["proposal"][y0:y1, x0:x1]),
            ]
            seam_sheet = Image.new("RGB", (2000, 846), "#162335")
            sdraw = ImageDraw.Draw(seam_sheet)
            sdraw.text((16, 10), f'{key} 1:1 XAI 3x3 seam crop ({x0}:{x1}, {y0}:{y1}) | '
                       f'R-grid edges={r_edges} | cond {code}', fill="white")
            for idx, (label, patch) in enumerate(seam_panels):
                px, py = (idx % 4) * 500 + 10, 34 + (idx // 4) * 270
                sdraw.text((px, py), label, fill="white")
                seam_sheet.paste(Image.fromarray(np.asarray(patch)), (px, py + 20))
            with BytesIO() as buf:
                seam_sheet.save(buf, format="JPEG", quality=94, subsampling=0, optimize=True)
                atomic_write(root / f"seam-{key}.jpg", [buf.getvalue()])
            has_seam_board = True

        out_rec = {
            "sample": {**{k: route[k] for k in keys}, "r_grid_edges": r_edges, "has_seam_board": has_seam_board},
            "variants": {v: group["record"] for v, group in groups.items()},
        }
        atomic_write(root / f"{key}.json", [canonical_bytes(out_rec) + b"\n"])
        print(f"Rendered {key} (r_grid_edges={r_edges}, seam_board={has_seam_board})", flush=True)


def publish(source, output, sample):
    output.mkdir(parents=True, exist_ok=True)
    keys = ("sample_id", "slot_id", "source_id", "group", "executed_condition")
    table, g7_subset_rows, cards, seam_cards, records = [], [], [], [], []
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
        r_edges = record["sample"]["r_grid_edges"]
        baseline = scalar_values(record["variants"]["G0"], "G0")
        base_scalars = {v: scalar_values(record["variants"][v], v) for v in ("G0", "G2", "G6")}
        for variant in ALL_VARIANTS:
            scores = scalar_values(record["variants"][variant], variant)
            if scores["keep_pixel_error"] != 0:
                raise ValueError(f"Keep pixel error is nonzero on {key} {variant}")
            delta_g0 = {f"delta_{k}": (v - baseline[k] if v is not None and baseline[k] is not None else None)
                        for k, v in scores.items()}
            base_name = G7_SPECS[variant][0] if variant in G7_SPECS else "G0"
            own_base = base_scalars[base_name]
            lpips_base = record["variants"][variant].get("lpips_base_B3")
            delta_own_grid = (
                scores["grid_residual_near"] - own_base["grid_residual_near"]
                if scores["grid_residual_near"] is not None and own_base["grid_residual_near"] is not None
                else None
            )
            row_dict = {
                **{k: row[k] for k in keys},
                "r_grid_edges": r_edges,
                "variant": variant,
                "base_variant": base_name,
                "lpips_base_B3": lpips_base,
                **scores,
                **delta_g0,
                "delta_base_grid_residual_near": delta_own_grid,
            }
            table.append(row_dict)
            if r_edges > 0 and (variant in {"G0", "G2", "G6"} or variant in G7_SPECS):
                g7_subset_rows.append(row_dict)

        record["variants"] = {v: {**r, **scalar_values(r, v)} for v, r in record["variants"].items()}
        records.append(record)

        image = source / f"{key}.jpg"
        with Image.open(image) as sheet:
            if sheet.size != (2048, 1080):
                raise ValueError(f"Unexpected board size for {key}: {sheet.size}")
            sheet.verify()
        (output / image.name).write_bytes(image.read_bytes())

        seam_link = ""
        seam_file = source / f"seam-{key}.jpg"
        if record["sample"]["has_seam_board"]:
            with Image.open(seam_file) as ssheet:
                if ssheet.size != (2000, 846):
                    raise ValueError(f"Unexpected seam board size for {key}: {ssheet.size}")
                ssheet.verify()
            (output / seam_file.name).write_bytes(seam_file.read_bytes())
            seam_link = f' · <a href="{seam_file.name}">Xem cận cảnh biên XAI 1:1</a>'
            seam_cards.append(
                f'<article id="seam-{key}"><h3>{key} · {escape(row["source_id"])} · R-grid edges={r_edges}</h3>'
                f'<a href="{seam_file.name}"><img src="{seam_file.name}" alt="Seam {key}" loading="lazy"></a></article>'
            )

        cards.append(
            f'<article id="{key}"><h2>{key} · {escape(row["source_id"])} · {row["group"]}'
            f'{seam_link}</h2>'
            f'<a href="{key}.jpg"><img src="{key}.jpg" alt="16-panel {key}" loading="lazy"></a>'
            + (f'<p>{escape(notes[key])}</p>' if key in notes else "") + '</article>'
        )

    write_csv(output / "per-slot.csv", table)

    summary = []
    for code in (*CODES, "All"):
        for variant in ALL_VARIANTS:
            rows = [r for r in table if (code == "All" or r["executed_condition"] == code)
                    and r["variant"] == variant]
            for metric in MEASURES:
                summary.append({
                    "condition": code, "variant": variant, "metric": metric,
                    **stats([r[metric] for r in rows]),
                    **{f"paired_{k}": v for k, v in stats([r[f"delta_{metric}"] for r in rows]).items()},
                })
    write_csv(output / "summary.csv", summary)

    # Focused G7 summary on the 7 slots that have artificial 3x3 XAI cuts touching INPAINT
    g7_summary = []
    for variant in ("G0", "G7_G0_12", "G7_G0_24", "G2", "G7_G2_12", "G7_G2_24", "G6", "G7_G6_12", "G7_G6_24"):
        rows = [r for r in g7_subset_rows if r["variant"] == variant]
        for metric in ("lpips_original_B3", "lpips_T_B3", "lpips_G0_B3", "dino_cosine",
                       "depth_consistency", "grid_residual_near", "road_R_lap", "road_R_over_T"):
            g7_summary.append({
                "subset": "r_grid_7_slots", "variant": variant, "metric": metric,
                **stats([r[metric] for r in rows]),
                **{f"paired_g0_{k}": v for k, v in stats([r[f"delta_{metric}"] for r in rows]).items()},
            })
    write_csv(output / "g7-grid-subset.csv", g7_summary)

    (output / "observations.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records), encoding="utf-8")

    html = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoCERA · Refinement Round 2 (G0–G4, G3, G6, G7)</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101924;color:#ecf3ff;font:16px/1.5 system-ui,sans-serif}
main{max-width:1960px;margin:auto;padding:24px}h1{font-size:clamp(1.5rem,4vw,2.3rem);margin:0}
a{color:#a5dcff}nav{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px}
nav a{padding:6px 11px;border:1px solid #53647d;border-radius:6px;text-decoration:none}
article{margin:20px 0;border:1px solid #435169;background:#182637;border-radius:8px;overflow:hidden}
article h2,article h3{font-size:1.05rem;margin:10px 14px}article p{color:#ccdaea;margin:8px 14px 15px}
img{width:100%;display:block}section.seams{margin-top:36px;border-top:2px solid #354760;padding-top:18px}
</style></head><body><main><header><h1>GeoCERA · Phase 5 Refinement Round 2 (G0/G1/G2/G4 + G3, G6, G7)</h1>
<p>Board 4×4: Hàng 1 (Original, T, G0, G1) · Hàng 2 (G2, G4, G3, G6) · Hàng 3 (G3 prop, G6 prop, G7-G0 12/24px) · Hàng 4 (G7-G2 12/24px, G7-G6 12/24px).</p>
<p><a href="README.md">Báo cáo</a> · <a href="summary.csv">Summary 12 biến thể</a> · <a href="g7-grid-subset.csv">Tổng hợp riêng 7 slot có biên XAI-R</a> · <a href="per-slot.csv">Per-slot (480 dòng)</a></p>
<nav><a href="#A01">A</a><a href="#B01">B</a><a href="#C01">C</a><a href="#D01">D</a><a href="#seams">Cận cảnh biên XAI 1:1 (7 slot)</a></nav></header>
""" + "\n".join(cards) + '\n<section id="seams" class="seams"><h2>Cận cảnh 1:1 các biên lưới XAI 3×3 trong vùng Inpaint (7 slot)</h2>\n' + "\n".join(seam_cards) + "\n</section></main></body></html>\n"
    (output / "index.html").write_text(html, encoding="utf-8")
    print(f"Verified 40 paired boards ({len(table)} metric rows) and {len(seam_cards)} seam close-up boards", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "publish"))
    for name in ("sample", "out", "source", "baseline", "round1", "stage0", "dataset",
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
