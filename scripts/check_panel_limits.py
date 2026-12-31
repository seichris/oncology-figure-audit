"""Exercise difficult within-figure cases with fixed synthetic inputs and retain misses."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from oncofig.controls import encode, texture
from oncofig.features import decode, describe_pixels
from oncofig.panels import MAX_PANEL_POINTS, find_panels
from oncofig.plates import corresponds, expected_region
from oncofig.storage import digest, now, run_dir, save, write

SIZE = 184
SEEDS = (185203, 792911, 650077)
NEGATIVES = ("array", "chart")
CASES = (*NEGATIVES, "scale80", "scale60", "small", "obscured")


def round_array(rng):
    """Repeat the geometry and vary the individual fields, edges and textures."""
    y, x = np.indices((SIZE, SIZE))
    values = rng.normal(196, 3, (SIZE, SIZE))
    for row in range(3):
        for col in range(3):
            dist = np.hypot(y - (row + 0.5) * SIZE / 3, x - (col + 0.5) * SIZE / 3)
            boundary = rng.uniform(21, 26) + rng.normal(0, 0.35, (SIZE, SIZE))
            values -= np.exp(-(((dist - boundary) / 2.5) ** 2)) * 55
            values[dist < boundary] -= rng.uniform(5, 24)
            values -= np.exp(-((dist / rng.uniform(8, 13)) ** 4)) * rng.uniform(70, 132)
    return cv.cvtColor(np.clip(values, 0, 255).astype(np.uint8), cv.COLOR_GRAY2RGB)


def line_chart(rng):
    canvas = np.full((SIZE, SIZE, 3), 255, np.uint8)
    black, gray = (0, 0, 0), (224, 224, 224)
    for k in range(5):
        x, y = 26 + 34 * k, 158 - 34 * k
        cv.line(canvas, (x, 10), (x, 158), gray)
        cv.line(canvas, (26, y), (175, y), gray)
        for pos in [(x - 3, 175), (3, y + 3)]:
            cv.putText(canvas, str(k * 5), pos, cv.FONT_HERSHEY_SIMPLEX, 0.35, black, 1, cv.LINE_AA)
    for i, color in enumerate(((45, 56, 124), (220, 52, 108))):
        points = np.array(
            [
                [27 + k * 14, int(np.clip(95 + 10 * i - 3 * k + rng.normal(0, 14), 20, 145))]
                for k in range(11)
            ],
            np.int32,
        )
        cv.polylines(canvas, [points], False, color, 1, cv.LINE_AA)
        for point in points:
            cv.circle(canvas, tuple(point), 2, color, -1, cv.LINE_AA)
    cv.line(canvas, (26, 10), (26, 158), black)
    cv.line(canvas, (26, 158), (175, 158), black)
    return canvas


def make(case, seed):
    rng = np.random.default_rng(seed)
    truth = None
    if case == "array":
        a, b = round_array(rng), round_array(rng)
    elif case == "chart":
        a, b = line_chart(rng), line_chart(rng)
    else:
        a, b = (texture(int(rng.integers(2**32)), SIZE) for _ in range(2))
        side = 64 if case == "small" else 150
        scale = {"scale60": 0.6, "scale80": 0.8}.get(case, 1.0)
        start = (SIZE - side) // 2
        patch = a[start : start + side, start : start + side]
        if scale != 1:
            edge = round(side * scale)
            patch = cv.resize(patch, (edge, edge), interpolation=cv.INTER_AREA)
        offset = (SIZE - len(patch)) // 2
        b[offset : offset + len(patch), offset : offset + len(patch)] = patch
        if case == "obscured":
            b[70:100, 17:167] = [235, 231, 236]
        truth = expected_region(10 + start, 30 + start, 215 + start, 30 + start, side, scale=scale)
    sheet = np.full((225, 409, 3), 255, np.uint8)
    for i, img in enumerate((a, b)):
        x = 10 + i * 205
        sheet[30:214, x : x + SIZE] = img
        cv.putText(sheet, chr(65 + i), (x, 22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (12, 12, 12), 2)
    return encode(sheet, True), truth


def measure(folder: Path):
    cv.setNumThreads(1)
    trials, counts = [], {}
    for case in CASES:
        count = Counter()
        for seed in SEEDS:
            for iteration in range(4):
                example_seed = seed + iteration
                data, target = make(case, example_seed)
                write(folder / "inputs" / digest(data), data)
                rgb = decode(data)
                features = describe_pixels(rgb, max_points=MAX_PANEL_POINTS)
                scan = find_panels(0, features, rgb)
                if target:
                    found = any(corresponds(asdict(m), target) for m in scan.matches)
                    count["planted"] += 1
                    count["localized"] += found
                    count["extra"] += len(scan.matches) - found
                    success = found
                else:
                    count["negatives"] += 1
                    count["flagged"] += bool(scan.matches)
                    count["extra"] += len(scan.matches)
                    success = not scan.matches
                trials.append(
                    {
                        "seed": example_seed,
                        "case": case,
                        "sha256": digest(data),
                        "truth": target,
                        "success": success,
                        "scan": asdict(scan),
                    }
                )
        counts[case] = dict(count)
        print(case, counts[case])
    save(
        folder / "measurements.json",
        {
            "measured_at": now(),
            "source_sha256": digest(Path(__file__).read_bytes()),
            "counts": counts,
            "trials": trials,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="panel-limits", help="Fresh local run name")
    folder = run_dir(parser.parse_args().run)
    if folder.exists():
        parser.error("Choose a fresh run name to keep previous measurements.")
    folder.mkdir(mode=0o700, parents=True)
    measure(folder)
