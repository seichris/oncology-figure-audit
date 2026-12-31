"""Measure recovery of known transformations on the local mix of figure styles."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from .controls import encode
from .features import decode, describe, describe_pixels, scaled, shortlist
from .panels import MAX_PANEL_POINTS, find_panels
from .plates import corresponds, expected_region
from .screen import figures
from .storage import digest, now, read, save
from .verify import verify
from .window import window_match

MODES = ("jpeg", "center-crop")
PANEL_MODES = ("panel-jpeg", "panel-mirror", "panel-resize")


def panel_probe(folder: Path, per_case: int, offset: int, *, random_crop: bool = False) -> dict:
    """Use one real crop per generated plate. No planted image enters the study."""
    manifest = folder / "manifest.json"
    items = figures(read(manifest))
    unique = {}
    for i, figure in enumerate(items):
        unique.setdefault(figure.sha256, i)
    stop = offset + len(PANEL_MODES) * per_case
    if not 1 <= per_case <= 100 or offset < 0 or stop > len(unique):
        raise ValueError(
            "Choose 1 to 100 per case and provide three distinct images per repetition."
        )
    cv.setNumThreads(1)
    trials = []
    totals = {mode: Counter() for mode in PANEL_MODES}
    for pos, key in enumerate(sorted(unique)[offset:stop]):
        index = unique[key]
        mode = PANEL_MODES[pos % len(PANEL_MODES)]
        image = decode(items[index].load(folder))
        h, w = image.shape[:2]
        side = min(h, w, 240)
        y, x = (h - side) // 2, (w - side) // 2
        if random_crop:
            y = int(key[-8:-4], 16) % (h - side + 1)
            x = int(key[-4:], 16) % (w - side + 1)
        plate = np.full((side + 20, 2 * side + 39, 3), 255, np.uint8)
        plate[10 : 10 + side, 10 : 10 + side] = image[y : y + side, x : x + side]
        truth = expected_region(
            10,
            10,
            side + 29,
            10,
            side,
            mirror=mode == "panel-mirror",
            scale=0.76 if mode == "panel-resize" else 1,
        )
        copy = cv.warpAffine(
            plate, np.array(truth["matrix"]), plate.shape[:2][::-1], borderValue=(255, 255, 255)
        )
        plate[:, side + 29 :] = copy[:, side + 29 :]
        raw = encode(plate, jpeg=True)
        pixels = decode(raw)
        f = describe_pixels(pixels, max_points=MAX_PANEL_POINTS)
        scan = find_panels(0, f, pixels)
        hits = [m for m in scan.matches if corresponds(asdict(m), truth)]
        if hits:
            outcome = hits[0].kind
        elif not scan.eligible:
            outcome = "insufficient_support"
        elif not scan.models:
            outcome = "no_model"
        else:
            outcome = "verification_or_location_miss"
        totals[mode][outcome] += 1
        trials.append(
            {
                "source_index": index,
                "mode": mode,
                "crop": [x, y, side, side],
                "truth": truth,
                "plate_sha256": digest(raw),
                "scan": asdict(scan),
                "outcome": outcome,
            }
        )
    output = {
        "measured_at": now(),
        "manifest_sha256": digest(manifest.read_bytes()),
        "per_case": per_case,
        "offset": offset,
        "source_files": len(items),
        "crop": "offset-crop" if random_crop else "center-crop",
        "jpeg_quality": 78,
        "totals": {k: dict(v) for k, v in totals.items()},
        "trials": trials,
    }
    save(folder / f"panel-probe-{offset}-{per_case}-{output['crop']}.json", output)
    return output


def probe(folder: Path, per_case: int = 32, offset: int = 0, *, random_crop: bool = False) -> dict:
    """Add known queries in memory. Keep the unaltered corpus as distractors for retrieval."""
    manifest = folder / "manifest.json"
    items = figures(read(manifest))
    unique = {}
    for i, figure in enumerate(items):
        unique.setdefault(figure.sha256, i)
    if per_case < 1 or per_case > 100 or offset < 0 or offset + 2 * per_case > len(unique):
        raise ValueError(
            "Choose 1 to 100 per case. The snapshot needs at least twice as many distinct images."
        )
    # Content digest order avoids selecting only high-detail or previously matched images.
    selected = [unique[key] for key in sorted(unique)[offset : offset + 2 * per_case]]
    modes = ("jpeg", "offset-crop") if random_crop else MODES
    variants = []
    for position, i in enumerate(selected):
        pixels = decode(items[i].load(folder))
        if position % 2:
            h, w = pixels.shape[:2]
            y, x = h // 4, w // 4
            if random_crop:
                # The last bytes select an offset independently of the digest ordering.
                y = int(items[i].sha256[-8:-4], 16) % (2 * (h // 4) + 1)
                x = int(items[i].sha256[-4:], 16) % (2 * (w // 4) + 1)
            pixels = pixels[y : y + h - 2 * (h // 4), x : x + w - 2 * (w // 4)]
        variants.append(encode(pixels, jpeg=True))

    def load(i):
        if i < len(items):
            return items[i].load(folder)
        return variants[i - len(items)]

    @lru_cache(maxsize=4)
    def native(i):
        return decode(load(i))

    def image(i):
        return scaled(native(i))

    cv.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        features = list(pool.map(lambda i: describe(load(i)), range(len(items) + len(variants))))
    # Only the source and its copy can cast votes for their pair. Keep every
    # distractor in the index so competing neighbours still affect both votes.
    candidates = shortlist(
        features, query_ids=set(selected) | set(range(len(items), len(features)))
    )
    totals = {mode: Counter() for mode in modes}
    trials = []
    for pos, i in enumerate(selected):
        j = len(items) + pos
        mode = modes[pos % 2]
        a, b = features[i], features[j]
        if a.pixel_hash and a.pixel_hash == b.pixel_hash:
            status = "pixel"
        elif not len(a.xy) or not len(b.xy):
            status = "insufficient_features"
        elif (i, j) not in candidates:
            status = "retrieval_miss"
        elif verify(i, j, candidates[i, j], features, image):
            status = "region"
        else:
            status = "verification_miss"
        if status not in {"pixel", "region"} and window_match(i, j, features, native):
            status = "window"
        totals[mode][status] += 1
        trials.append({"source_index": i, "mode": mode, "outcome": status})

    output = {
        "measured_at": now(),
        "manifest_sha256": digest(manifest.read_bytes()),
        "per_case": per_case,
        "offset": offset,
        "crop": modes[1],
        "source_files": len(items),
        "jpeg_quality": 78,
        "totals": {k: dict(v) for k, v in totals.items()},
        "trials": trials,
    }
    save(folder / f"probe-{offset}-{per_case}-{modes[1]}.json", output)
    return output
