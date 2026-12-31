"""Generated figure plates with known within-file regions, ordinary repetitions and misses."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from .controls import encode, texture
from .panels import KINDS, outlines
from .screen import figures, screen
from .storage import Figure, digest, now, read, save, write

POSITIVE = (
    "exact",
    "jpeg",
    "mirror",
    "negative",
    "mirror-negative",
    "quarter-turn",
    "rotated-scale",
    "embedded-crop",
    "sparse-chart",
    "touching",
    "two-pairs",
    "three-copies",
)
NEGATIVE = (
    "same-axes",
    "shared-legend",
    "independent-bands",
    "round-fields",
    "same-labels",
    "periodic",
    "flat",
    "independent-textures",
)


def chart(rng, size):
    image = np.full((size, size, 3), 255, np.uint8)
    for i in range(12):
        x = i * 13 + 19
        top = int(rng.integers(16, 136))
        cv.rectangle(image, (x, top), (x + 8, size - 16), (35, 68, 85), -1)
    for k in range(16, size - 14, 33):
        cv.line(image, (6, k), (13, k), (0, 0, 0), 2)
    cv.line(image, (13, 7), (13, size - 15), (0, 0, 0), 2)
    cv.line(image, (13, size - 15), (size - 5, size - 15), (0, 0, 0), 2)
    return image


def distractor(rng, size, case):
    if case == "same-axes":
        return chart(rng, size)
    if case == "flat":
        return np.full((size, size, 3), rng.integers(80, 190), np.uint8)
    if case == "periodic":
        y, x = np.indices((size, size))
        period = int(rng.integers(6, 12))
        value = np.where((x // period + y // period) % 2, 70, 200).astype(np.uint8)
        return cv.cvtColor(value, cv.COLOR_GRAY2RGB)
    if case in {"round-fields", "independent-bands"}:
        y, x = np.indices((size, size))
        noise = rng.normal(0, 8, (size, size))
        if case == "round-fields":
            radius = np.hypot(x - size / 2, y - size / 2)
            signal = 205 - 0.017 * radius**2 - 153 * (radius < rng.uniform(27, 40) + noise * 0.18)
        else:
            signal = np.full((size, size), 205.0)
            for row in range(4):
                for col in range(5):
                    a, b = (col + 0.5) * size / 5, (row + 0.5) * size / 4 + rng.normal(0, 1.2)
                    signal -= rng.uniform(25, 175) * np.exp(
                        -(((x - a) / 12) ** 4) - ((y - b) / 5) ** 2
                    )
        return cv.cvtColor(np.clip(signal + noise, 0, 255).astype(np.uint8), cv.COLOR_GRAY2RGB)
    im = texture(int(rng.integers(2**32)), size)
    if case in {"shared-legend", "same-labels"}:
        cv.rectangle(im, (0, 0), (size - 1, 39), (255, 255, 255), -1)
        cv.putText(
            im, "Control   Day 01", (6, 23), cv.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv.LINE_AA
        )
        cv.line(im, (size - 56, size - 13), (size - 9, size - 13), (255, 255, 255), 4)
        if case == "shared-legend":
            cv.rectangle(im, (0, 0), (68, 106), (255, 255, 255), -1)
            for k in range(4):
                y = 36 + k * 19
                cv.circle(im, (9, y), 5, (48 + k * 34, 114, 65), -1)
                cv.putText(
                    im,
                    f"Set {k}",
                    (20, y + 4),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    1,
                    cv.LINE_AA,
                )
    return im


def expected_region(x, y, u, v, size, *, angle=0, scale=1, mirror=False, negative=False):
    center = (size - 1) / 2
    matrix = cv.getRotationMatrix2D((center, center), angle, scale)
    if mirror:
        matrix[:, 2] += matrix[:, 0] * (size - 1)
        matrix[:, 0] *= -1
    matrix[:, 2] += (u, v) - matrix[:, :2] @ (x, y)
    return {
        "box": [x, y, size, size],
        "matrix": matrix.tolist(),
        "mirror": mirror,
        "negative": negative,
    }


def plate(seed: int, case: str):
    """Use only invented imagery. Truth coordinates are kept out of the scan."""
    rng = np.random.default_rng(seed)
    size = 184
    points = [(15, 35), (218, 35), (15, 249), (218, 249)]
    canvas = np.full((452, 419, 3), 255, np.uint8)
    for n, (x, y) in enumerate(points):
        cv.putText(canvas, chr(65 + n), (x, y - 8), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        generator = np.random.default_rng(seed) if case in {"periodic", "flat"} else rng
        canvas[y : y + size, x : x + size] = distractor(generator, size, case)
    truth = []
    if case in NEGATIVE:
        return canvas, truth
    if case not in POSITIVE:
        raise ValueError("Unknown plate")
    if case == "touching":
        canvas = np.hstack([canvas[35:219, 15:199]] * 2)
        return canvas, [expected_region(0, 0, size, 0, size)]
    if case == "sparse-chart":
        canvas[35:219, 15:199] = chart(rng, size)

    def paste(i, j, side=size, offset=0, **options):
        x, y = points[i]
        u, v = points[j]
        spec = expected_region(x + offset, y + offset, u + offset, v + offset, side, **options)
        matrix = np.array(spec["matrix"])
        region = np.zeros(canvas.shape[:2], np.uint8)
        region[y + offset : y + offset + side, x + offset : x + offset + side] = 1
        mask = cv.warpAffine(region, matrix, region.shape[::-1], flags=cv.INTER_NEAREST) > 0
        source = 255 - canvas if spec["negative"] else canvas
        canvas[mask] = cv.warpAffine(source, matrix, region.shape[::-1])[mask]
        truth.append(spec)

    if case == "two-pairs":
        paste(0, 1)
        paste(2, 3)
    elif case == "three-copies":
        paste(0, 1)
        paste(0, 2)
        truth.append(expected_region(*points[1], *points[2], size))
    elif case == "rotated-scale":
        paste(0, 3, angle=14, scale=0.77)
    elif case == "quarter-turn":
        paste(0, 2, angle=90)
    elif case == "embedded-crop":
        paste(0, 3, side=88, offset=44)
    else:
        paste(0, 1, mirror="mirror" in case, negative="negative" in case)
    return canvas, truth


def corresponds(match, truth: dict) -> bool:
    """Check both position and mapping, including reversed discovery order."""
    if (match["mirror"], match["negative"]) != (truth["mirror"], truth["negative"]):
        return False
    x, y, w, h = truth["box"]
    box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)
    matrix = np.array(truth["matrix"])
    source, target = outlines(np.array(match["matrix"]), np.array(match["hull"]))
    for a, b in [(source, target), (target, source)]:
        area, _ = cv.intersectConvexConvex(cv.convexHull(a), box)
        if area < 0.8 * cv.contourArea(a) or area < 0.05 * w * h:
            continue
        error = np.linalg.norm(cv.transform(a[None], matrix)[0] - b, axis=1)
        if error.max() <= 3:
            return True
    return False


def evaluate_plates(folder: Path, result: dict) -> dict:
    expected = read(folder / "expected.json")
    items = figures(read(folder / "manifest.json"))
    trials = []
    planted, detected, extras = Counter(), Counter(), Counter()
    negatives, flagged = Counter(), Counter()
    for i, item in enumerate(items):
        trial = expected[item.article]
        case = trial["case"]
        pending = list(trial["regions"])
        found = {}
        extra = []
        observed = [m for m in result["pairs"] if m["left"] == i and m["kind"] in KINDS]
        if not pending:
            negatives[case] += 1
            flagged[case] += bool(observed)
        planted[case] += len(pending)
        for match in observed:
            target = next((t for t in pending if corresponds(match, t)), None)
            if target is None:
                extra.append(match["id"])
                extras[case] += 1
            else:
                pending.remove(target)
                detected[case] += 1
                found[match["id"]] = target
        trials.append(
            {
                "figure": i,
                "case": case,
                "recovered": found,
                "missed": pending,
                "extra": extra,
                "scan": result["panel_scans"][i],
            }
        )
    summary = {
        "scope": "panels",
        "detected": sum(detected.values()),
        "planted": sum(planted.values()),
        "negative_figures": sum(negatives.values()),
        "flagged_negatives": sum(flagged.values()),
        "extra_regions": sum(extras.values()),
        "trials": trials,
        "cases": {
            k: {
                "detected": detected[k],
                "planted": planted[k],
                "negatives": negatives[k],
                "flagged_negatives": flagged[k],
                "extras": extras[k],
            }
            for k in planted
        },
    }
    save(folder / "controls.json", summary)
    return summary


def calibrate_plates(folder: Path, seed: int, repeats: int) -> dict:
    if (folder / "study.json").exists():
        raise ValueError("Cannot replace a literature snapshot with controls")
    manifest = {
        "complete": True,
        "started_at": now(),
        "synthetic": True,
        "panel_controls": True,
        "seed": seed,
        "repeats": repeats,
        "articles": {},
        "errors": {},
        "exclusions": {},
    }
    expected = {}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        for case in POSITIVE + NEGATIVE:
            example_seed = int(rng.integers(2**32))
            pixels, truth = plate(example_seed, case)
            raw = encode(pixels, case not in {"exact", "periodic", "flat", "three-copies"})
            article = f"Plate-{len(manifest['articles']) + 1:03}"
            fig = Figure(
                article,
                "Plate",
                "Invented images for within-figure controls.",
                article,
                digest(raw),
            )
            write(fig.path(folder), raw)
            manifest["articles"][article] = {
                "status": "included",
                "figures": [asdict(fig)],
                "unavailable": 0,
            }
            expected[article] = {"case": case, "seed": example_seed, "regions": truth}
    save(folder / "manifest.json", manifest)
    save(folder / "expected.json", expected)
    return evaluate_plates(folder, screen(folder))
