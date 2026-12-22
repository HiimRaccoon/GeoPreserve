"""Render compact four-panel quality review sheets."""

import numpy as np
from PIL import Image, ImageDraw

from geocera.artifacts import atomic_write


def write_review(directory, source, caps, proposal, synthetic, route):
    from .runner import png_bytes

    colors = np.array([[238, 65, 78], [247, 212, 51], [24, 199, 119]], dtype=np.uint8)
    overlay = np.rint(source * .6 + colors[caps] * .4).astype(np.uint8)
    proposed = (np.rint(np.clip(proposal, 0, 1) * 255).astype(np.uint8)
                if proposal is not None else None)
    for name, pixels in (("source", source), ("permission-overlay", overlay), ("proposal", proposed)):
        if pixels is not None:
            atomic_write(directory / f"{name}.png", [png_bytes(pixels)])
    sheet = Image.new("RGB", (1200, 680), "#152134")
    draw = ImageDraw.Draw(sheet)
    code = route["executed_condition"] or "Exposure Only"
    draw.text((16, 12), f'{route["method"]} | {route["slot_id"]} | {code} | {route["source_id"]}',
              fill="white")
    for index, (title, pixels) in enumerate(zip(
        ("Source", "Permissions: red Keep / yellow Light / green Inpaint",
         "Diffusion proposal", "Synthetic"), (source, overlay, proposed, synthetic), strict=True,
    )):
        x = 600 * (index % 2)
        y = 34 + 320 * (index // 2)
        draw.text((x + 16, y), title, fill="white")
        if pixels is not None:
            image = Image.fromarray(pixels)
            image.thumbnail((572, 288), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (600 - image.width) // 2, y + 20))
    atomic_write(directory / "review.png", [png_bytes(np.asarray(sheet))])
