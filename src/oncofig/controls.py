"""Planted visual overlaps in procedural, nonclinical textures with known pair labels."""

from collections import Counter
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .screen import pair_id, screen
from .storage import Figure, digest, now, read, save, write

CASES = ("exact", "jpeg", "crop", "mirror", "negative", "mirror-negative", "small-crop")


def texture(seed: int, size: int = 360) -> np.ndarray:
    """Distinct multiscale contours and grain, without any real photographs."""
    rng = np.random.default_rng(seed)
    field = np.zeros((size, size), np.float32)
    for scale, strength in ((7, 0.9), (24, 0.5), (72, 0.32), (180, 0.12)):
        layer = rng.standard_normal((scale, scale)).astype(np.float32)
        field += strength * cv.resize(layer, (size, size), interpolation=cv.INTER_CUBIC)
    level = np.clip(field * 48 + 128, 0, 255).astype(np.uint8)
    rgb = cv.cvtColor(cv.applyColorMap(level, cv.COLORMAP_VIRIDIS), cv.COLOR_BGR2RGB)
    rgb[(level % 37) < 2] = [231, 221, 175]
    return rgb


def encode(rgb: np.ndarray, jpeg: bool = False) -> bytes:
    out = BytesIO()
    Image.fromarray(rgb).save(out, "JPEG" if jpeg else "PNG", quality=78)
    return out.getvalue()


def plant(a: np.ndarray, b: np.ndarray, case: str):
    if case in {"exact", "jpeg"}:
        return a.copy()
    side = 76 if case == "small-crop" else 164
    patch = a[62 : 62 + side, 33 : 33 + side].copy()
    if "mirror" in case:
        patch = patch[:, ::-1]
    if "negative" in case:
        patch = 255 - patch
    if case == "crop":
        patch = cv.resize(np.rot90(patch), (142, 142), interpolation=cv.INTER_AREA)
    h, w = patch.shape[:2]
    b[145 : 145 + h, 152 : 152 + w] = patch
    return b


def make_controls(folder: Path, seed: int, repeats: int) -> dict:
    if (folder / "study.json").exists():
        raise ValueError("Cannot replace a literature snapshot with controls")
    manifest = {
        "complete": True,
        "started_at": now(),
        "synthetic": True,
        "seed": seed,
        "repeats": repeats,
        "articles": {},
        "errors": {},
        "exclusions": {},
    }
    expected = {}

    def add(image, jpeg=False):
        data = encode(image, jpeg)
        article = f"Control-{len(manifest['articles']) + 1:03}"
        fig = Figure(
            article, "Plate 1", "Procedural texture. No journal content.", article, digest(data)
        )
        write(fig.path(folder), data)
        manifest["articles"][article] = {
            "status": "included",
            "figures": [asdict(fig)],
            "unavailable": 0,
        }
        return fig

    rng = np.random.default_rng(seed)

    def image():
        return texture(int(rng.integers(2**32)))

    for _ in range(repeats):
        for case in CASES:
            a = image()
            b = plant(a, image(), case)
            first, second = add(a), add(b, case != "exact")
            expected[pair_id(first, second)] = case
        # Distractors deliberately share the same typographic frame.
        for _n in range(4):
            framed = cv.copyMakeBorder(
                image(), 45, 30, 15, 15, cv.BORDER_CONSTANT, value=(255, 255, 255)
            )
            cv.putText(
                framed, "A    SAMPLE   /   01", (20, 31), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
            )
            add(framed)
    save(folder / "manifest.json", manifest)
    save(folder / "expected.json", expected)
    return expected


def evaluate(folder: Path, result: dict) -> dict:
    expected = read(folder / "expected.json")
    observed = {p["id"] for p in result["pairs"] if p["left"] != p["right"]}
    counts = Counter(expected.values())
    hits = Counter(expected[k] for k in observed & expected.keys())
    report = {
        "cases": {k: {"detected": hits[k], "planted": counts[k]} for k in counts},
        "detected": sum(hits.values()),
        "planted": len(expected),
        "other_pairs": result["coverage"]["possible_pairs"] - len(expected),
        "unexpected": len(observed - expected.keys()),
        "unexpected_panels": result["coverage"]["panel_matches"],
        "missed": sorted(expected.keys() - observed),
    }
    save(folder / "controls.json", report)
    return report


def calibrate(folder: Path, seed: int = 2024, repeats: int = 3) -> dict:
    make_controls(folder, seed, repeats)
    return evaluate(folder, screen(folder))
