"""Rebuild the public illustration from two seeded textures. No path or article inputs."""

from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from oncofig.controls import encode, plant, texture
from oncofig.features import decode, describe, shortlist
from oncofig.verify import aligned, verify


def example() -> bytes:
    cv.setNumThreads(1)
    original = texture(451)
    mirrored = plant(original, texture(943), "mirror")
    encoded = [encode(original), encode(mirrored, jpeg=True)]
    images = [decode(data) for data in encoded]
    features = [describe(data) for data in encoded]
    match = verify(0, 1, shortlist(features)[0, 1], features, images.__getitem__)
    if not match or not match.mirror:
        raise ValueError("The mirrored control was missed")
    matrix, hull = np.array(match.matrix), np.array(match.hull, np.int32)
    a, b, mask = aligned(*images, matrix, hull, False)
    first, second = (cv.cvtColor(pixels, cv.COLOR_RGB2GRAY) for pixels in (a, b))
    overlay = np.dstack((second, first, second))
    overlay[~mask] //= 3
    inverse = cv.invertAffineTransform(matrix)
    left_hull = cv.transform(hull[:, None, :].astype(np.float32), inverse).reshape(-1, 2)
    sheet = Image.new("RGB", (1152, 448), "#132f32")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    panels = [
        ("A   /   Original", images[0], left_hull),
        ("B   /   Mirrored crop", images[1], hull),
        ("A + B   /   Aligned detail", overlay, None),
    ]
    for i, (label, pixels, outline) in enumerate(panels):
        x = 18 + i * 378
        draw.text((x, 20), label, font=font, fill="#ecf7f1")
        panel = Image.fromarray(pixels)
        if outline is not None:
            pen = ImageDraw.Draw(panel)
            points = [tuple(row) for row in outline.tolist()]
            for color, width in [("#132f32", 7), ("#ffd358", 4)]:
                pen.line([*points, points[0]], fill=color, width=width, joint="curve")
        panel = panel.resize((360, 360), Image.Resampling.BICUBIC)
        sheet.paste(panel, (x, 55))
    buf = BytesIO()
    sheet.save(buf, "JPEG", quality=90, optimize=True)
    return buf.getvalue()


if __name__ == "__main__":
    Path("docs/synthetic-example.jpg").write_bytes(example())
