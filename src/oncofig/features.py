"""Small CPU index for a bounded pilot. Only decoded pixels enter retrieval."""

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations, islice, zip_longest

import cv2 as cv
import numpy as np
from PIL import Image

from .storage import digest

MAX_PIXELS = 16_000_000
LONG_EDGE = 1024
MAX_POINTS = 1200
STRIDE = 8
MIN_INLIERS = 10
# Reflection and contrast inversion are independent, including their combination.
VARIANTS = ((False, False), (True, False), (False, True), (True, True))


@dataclass
class Features:
    pixel_hash: str | None
    xy: np.ndarray
    descriptors: np.ndarray
    shape: tuple[int, int]
    preview: np.ndarray | None


def decode(raw: bytes) -> np.ndarray:
    with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
        if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single image of at most 16 megapixels")
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            white = Image.new("RGB", rgba.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            image = white
        return np.asarray(image.convert("RGB"))


def scaled(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    factor = LONG_EDGE / max(w, h)
    if factor >= 1:
        return rgb
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv.resize(rgb, size, interpolation=cv.INTER_AREA)


def texture_mask(gray: np.ndarray) -> np.ndarray:
    # Prefer busy, continuous-tone patches over white margins, axes and printed letters.
    detail = cv.absdiff(gray, cv.GaussianBlur(gray, (0, 0), 2))
    midtones = cv.inRange(gray, 16, 239)
    busy = cv.inRange(detail, 4, 255)
    return ((cv.blur(midtones, (31, 31)) >= 102) & (cv.blur(busy, (31, 31)) >= 51)).astype(
        np.uint8
    ) * 255


def describe(raw: bytes) -> Features:
    rgb = decode(raw)
    gray = cv.cvtColor(scaled(rgb), cv.COLOR_RGB2GRAY)
    pixel_hash = digest(str(rgb.shape).encode() + rgb.tobytes()) if gray.std() >= 3 else None
    h, w = rgb.shape[:2]
    preview = None
    if pixel_hash and min(h, w) >= 64 and max(h, w) <= 4096:
        rows, cols = h // STRIDE, w // STRIDE
        native = cv.cvtColor(rgb[: rows * STRIDE, : cols * STRIDE], cv.COLOR_RGB2GRAY)
        reduced = cv.resize(native, (cols, rows), interpolation=cv.INTER_AREA)
        if reduced.std() >= 2:
            preview = reduced
    sift = cv.SIFT_create(contrastThreshold=0.025)
    points = sift.detect(gray, texture_mask(gray)) if min(gray.shape) >= 32 else []
    # Spatial round-robin keeps one very busy panel from using every slot.
    cells = defaultdict(list)
    for point in sorted(points, key=lambda p: -p.response):
        cell = tuple(int(c // 64) for c in point.pt)
        cells[cell].append(point)
    ordered = (p for row in zip_longest(*cells.values()) for p in row if p is not None)
    chosen = list(islice(ordered, MAX_POINTS))
    if len(chosen) < MIN_INLIERS:
        return Features(
            pixel_hash,
            np.empty((0, 2), np.float32),
            np.empty((0, 128), np.float32),
            (h, w),
            preview,
        )
    keypoints, descriptors = sift.compute(gray, chosen)
    xy = np.array([p.pt for p in keypoints], dtype=np.float32)
    # RootSIFT. Squared L2 on these rows is proportional to squared Hellinger distance.
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1)
    return Features(pixel_hash, xy, np.sqrt(descriptors), (h, w), preview)


def transform(descriptors: np.ndarray, mirror: bool, negative: bool) -> np.ndarray:
    """Reindex SIFT's orientation-normalized 4x4 cells with 8 gradient bins each."""
    cells = descriptors.reshape(-1, 4, 4, 8)
    if mirror:
        cells = cells[:, ::-1, :, :][:, :, :, [0, 7, 6, 5, 4, 3, 2, 1]]
    if negative:
        # Contrast reversal rotates the dominant orientation and the gradients by pi.
        cells = cells[:, ::-1, ::-1, :]
    return np.ascontiguousarray(cells.reshape(-1, 128))


def identical(items: list[Features]) -> set[tuple[int, int]]:
    groups = defaultdict(list)
    for i, item in enumerate(items):
        if item.pixel_hash:
            groups[item.pixel_hash].append(i)
    return {pair for group in groups.values() for pair in combinations(group, 2)}


def shortlist(items: list[Features]) -> dict[tuple[int, int], set[tuple[bool, bool]]]:
    """Find candidate pairs by votes from distinctive local descriptors."""
    pairs = defaultdict(set)
    counts = [len(item.xy) for item in items]
    if np.count_nonzero(counts) < 2:
        return {}
    owners = np.repeat(np.arange(len(items)), counts)
    cv.setRNGSeed(42)
    vectors = np.concatenate([item.descriptors for item in items])
    index = cv.flann_Index(vectors, {"algorithm": 1, "trees": 4})
    for i, item in enumerate(items):
        if not len(item.xy):
            continue
        for variant in VARIANTS:
            query = transform(item.descriptors, *variant)
            ids, distances = index.knnSearch(query, 6, params={"checks": 64})
            targets = owners[ids]
            distances[targets == i] = np.inf
            best = distances.argmin(axis=1)
            first, second = np.partition(distances, 1, axis=1)[:, :2].T
            # OpenCV FLANN returns squared Euclidean distances.
            keep = (first < 0.6**2) & (first < 0.8**2 * second)
            votes = np.bincount(targets[np.arange(len(ids)), best][keep], minlength=len(items))
            for j in np.flatnonzero(votes >= 4).tolist():
                pairs[min(i, j), max(i, j)].add(variant)
    return dict(pairs)
