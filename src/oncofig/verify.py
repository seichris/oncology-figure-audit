"""Recheck each retrieval independently using geometry and aligned image detail."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .features import MIN_INLIERS, Features, transform

MIN_CORRELATION = 0.60
MIN_GAIN = 0.20
SHIFT = 6


@dataclass(frozen=True)
class Match:
    left: int
    right: int
    kind: str
    mirror: bool = False
    negative: bool = False
    inliers: int | None = None
    correlation: float | None = None
    shifted: float | None = None
    matrix: list[list[float]] | None = None
    hull: list[list[int]] | None = None


def geometry(a: Features, b: Features, mirror: bool, negative: bool):
    query = transform(a.descriptors, mirror, negative)
    matcher = cv.BFMatcher(cv.NORM_L2)
    nearest = matcher.knnMatch(query, b.descriptors, k=2)
    good = [m for m, n in nearest if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None
    reverse = matcher.match(b.descriptors, query)
    # SIFT can emit several orientations at the same point. Count that location once.
    left, right = [], []
    seen_a, seen_b = set(), set()
    for m in sorted(good, key=lambda match: match.distance):
        if reverse[m.trainIdx].trainIdx != m.queryIdx:
            continue
        pa, pb = a.xy[m.queryIdx], b.xy[m.trainIdx]
        ia, ib = tuple(np.rint(pa)), tuple(np.rint(pb))
        if ia in seen_a or ib in seen_b:
            continue
        left.append(pa)
        right.append(pb)
        seen_a.add(ia)
        seen_b.add(ib)
    if len(left) < MIN_INLIERS:
        return None
    src, dst = np.array(left), np.array(right)
    fit = fit_similarity(src, dst, mirror)
    if fit is None:
        return None
    matrix, keep = fit
    hull = footprint(src[keep], dst[keep], matrix)
    if hull is None:
        return None
    return matrix, hull, int(keep.sum())


def fit_similarity(src: np.ndarray, dst: np.ndarray, mirror: bool):
    """Return the mapping in original coordinates and its consensus set."""
    if mirror:
        src = src.copy()
        src[:, 0] *= -1
    matrix, mask = cv.estimateAffinePartial2D(
        src, dst, method=cv.RANSAC, ransacReprojThreshold=2.5, maxIters=2000, confidence=0.995
    )
    if matrix is None or int(mask.sum()) < MIN_INLIERS:
        return None
    if mirror:
        matrix[:, 0] *= -1
    return matrix, mask.ravel().astype(bool)


def footprint(src: np.ndarray, dst: np.ndarray, matrix: np.ndarray):
    if not 0.33 <= np.linalg.norm(matrix[:, 0]) <= 3:
        return None
    for cloud in (src, dst):
        if cv.contourArea(cv.convexHull(cloud)) < 900 or np.ptp(cloud, axis=0).min() < 24:
            return None
    return np.rint(cv.convexHull(dst).reshape(-1, 2)).astype(np.int32)


def aligned(a: np.ndarray, b: np.ndarray, matrix: np.ndarray, hull: np.ndarray, negative: bool):
    """Warp A into B's frame, retaining a validity mask for genuine overlapping pixels."""
    x, y, w, h = cv.boundingRect(hull)
    x0, y0 = max(x - 16, 0), max(y - 16, 0)
    target = b[y0 : y + h + 16, x0 : x + w + 16]
    height, width = target.shape[:2]
    local = matrix.copy()
    local[:, 2] -= (x0, y0)
    source = cv.warpAffine(a, local, (width, height))
    if negative:
        source = 255 - source
    valid = cv.warpAffine(np.full(a.shape[:2], 255, np.uint8), local, (width, height))
    shape = np.zeros_like(valid)
    cv.fillConvexPoly(shape, hull - np.array([x0, y0], np.int32), 255)
    mask = (shape > 0) & (cv.erode(valid, np.ones((13, 13), np.uint8)) == 255)
    return source, target, mask


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    norm = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / norm) if norm > 1e-6 else 0.0


def detail_metrics(
    a: np.ndarray, b: np.ndarray, matrix: np.ndarray, hull: np.ndarray, negative: bool
):
    aa, bb, mask = aligned(a, b, matrix, hull, negative)
    mask[:SHIFT, :] = mask[-SHIFT:, :] = mask[:, :SHIFT] = mask[:, -SHIFT:] = False
    if mask.sum() < 800:
        return None

    def detail(img):
        gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY).astype(np.float32)
        return gray - cv.GaussianBlur(gray, (0, 0), 2)

    left = detail(aa)[mask]
    right = detail(bb)
    actual = correlation(left, right[mask])
    controls = [
        correlation(left, np.roll(right, shift, axis=axis)[mask])
        for shift in (-SHIFT, SHIFT)
        for axis in (0, 1)
    ]
    return actual, max(controls)


def score(a: np.ndarray, b: np.ndarray, matrix: np.ndarray, hull: np.ndarray, negative: bool):
    metrics = detail_metrics(a, b, matrix, hull, negative)
    if metrics is None:
        return None
    actual, baseline = metrics
    if actual < MIN_CORRELATION or actual - baseline < MIN_GAIN:
        return None
    return actual, baseline


def verify(
    i: int, j: int, variants: set, items: list[Features], image: Callable[[int], np.ndarray]
) -> Match | None:
    best = None
    for mirror, negative in sorted(variants):
        model = geometry(items[i], items[j], mirror, negative)
        if model is None:
            continue
        matrix, hull, count = model
        evidence = score(image(i), image(j), matrix, hull, negative)
        if evidence is None:
            continue
        corr, shifted = evidence
        if best is None or corr > best.correlation:
            best = Match(
                i,
                j,
                "region",
                mirror,
                negative,
                count,
                corr,
                shifted,
                matrix.tolist(),
                hull.tolist(),
            )
    return best
