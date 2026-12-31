"""Look for distinct, non-overlapping regions within one working-resolution figure."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import cv2 as cv
import numpy as np

from .features import MAX_POINTS, MIN_INLIERS, VARIANTS, Features, local_points, transform
from .verify import Match, aligned, correlation, detail_metrics, fit_similarity, footprint
from .window import locate

MIN_SEPARATION = 24
MAX_PANEL_POINTS = 2000
MIN_DETAIL = 0.80
MIN_GAIN = 0.30
MIN_TILE = 52
MAX_TILES = 64
MIN_TILE_DETAIL = 0.94
MIN_TILE_LUMA = 0.98
MAX_REPEAT = 0.98
MIN_WIDE = 80
KINDS = {"panel", "panel-tile", "panel-wide"}


@dataclass
class PanelScan:
    feature_eligible: bool = False
    wide_eligible: bool = False
    tiles: int = 0
    tile_pairs: int = 0
    models: int = 0
    matches: list[Match] = field(default_factory=list)

    @property
    def eligible(self) -> bool:
        return self.feature_eligible or self.wide_eligible or self.tile_pairs > 0


def outlines(matrix: np.ndarray, hull: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = hull.astype(np.float32)
    source = cv.transform(target[None], cv.invertAffineTransform(matrix))[0]
    return source, target


def separate(a: np.ndarray, b: np.ndarray) -> bool:
    """At least one axis must separate the complete proposed regions."""
    return bool(np.any((a.max(0) < b.min(0)) | (b.max(0) < a.min(0))))


def redundant(a: Match, b: Match) -> bool:
    """Collapse repeat detections only if both footprints coincide, in either order."""

    def overlap(x, y):
        area, _ = cv.intersectConvexConvex(cv.convexHull(x), cv.convexHull(y))
        return area >= 0.6 * min(cv.contourArea(x), cv.contourArea(y))

    u, v = outlines(np.array(a.matrix), np.array(a.hull))
    x, y = outlines(np.array(b.matrix), np.array(b.hull))
    return (overlap(u, x) and overlap(v, y)) or (overlap(u, y) and overlap(v, x))


def tiles(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Approximate panels separated by light gutters. Do not rely on labels or metadata."""
    mask = cv.morphologyEx((gray < 240).astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv.connectedComponentsWithStats(mask)
    return sorted(
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in stats[1:]
        if min(w, h) >= MIN_TILE and area >= 0.05 * w * h
    )


def links(xy, descriptors, allowed: np.ndarray, mirror: bool, negative: bool):
    # The descriptor permutation is an involutive isometry, so the distance matrix
    # is symmetric. Require reciprocal choices and keep an undirected edge once.
    query = transform(descriptors, mirror, negative)
    nearest = cv.BFMatcher().knnMatch(query, descriptors, k=3, mask=allowed)
    edges = {}
    for row in nearest:
        if len(row) < 2:
            continue
        best, second = row[:2]
        if best.distance < min(0.55, 0.75 * second.distance):
            edges[best.queryIdx, best.trainIdx] = best.distance
        elif second.distance < 0.15 and len(row) == 3 and second.distance < 0.75 * row[2].distance:
            # Three nearly identical copies can have two equally good neighbours.
            for m in (best, second):
                edges[m.queryIdx, m.trainIdx] = m.distance
    seen = set()
    for (i, j), _ in sorted(edges.items(), key=lambda entry: entry[1]):
        if i >= j or (j, i) not in edges:
            continue
        key = tuple(sorted((tuple(np.rint(xy[i])), tuple(np.rint(xy[j])))))
        if key not in seen:
            seen.add(key)
            yield i, j


def models(xy: np.ndarray, edges: list, labels: np.ndarray, mirror: bool):
    # Split by distinct components when possible. This keeps two panel pairs
    # translated by the same offset from producing a single oversized hull.
    groups = defaultdict(list)
    for i, j in edges:
        a, b = labels[i], labels[j]
        groups[tuple(sorted((a, b))) if a and b and a != b else ()].append((i, j))
    for group in groups.values():
        if len(group) < MIN_INLIERS:
            continue
        # OpenCV SIFT doubles the initial image by bilinear resize. Its keypoint
        # coordinates carry a quarter-pixel offset, which changes sign on reflection.
        points = xy[np.asarray(group)] - 0.25
        for axis in (0, 1):
            # For disjoint boxes one of these orderings is consistent for every inlier.
            reverse = points[:, 0, axis] > points[:, 1, axis]
            ordered = points.copy()
            ordered[reverse] = ordered[reverse, ::-1]
            while len(ordered) >= MIN_INLIERS:
                fit = fit_similarity(ordered[:, 0].copy(), ordered[:, 1].copy(), mirror)
                if fit is None:
                    break
                matrix, keep = fit
                consensus, ordered = ordered[keep], ordered[~keep]
                # Multiple SIFT orientations at the same location count only once.
                unique = []
                first, second = set(), set()
                for a, b in consensus:
                    u, v = tuple(np.rint(a)), tuple(np.rint(b))
                    if u not in first and v not in second:
                        unique.append((a, b))
                        first.add(u)
                        second.add(v)
                if len(unique) < MIN_INLIERS:
                    continue
                cloud = np.array(unique)
                hull = footprint(cloud[:, 0].copy(), cloud[:, 1].copy(), matrix)
                if hull is not None and separate(*outlines(matrix, hull)):
                    yield matrix, hull, len(unique)


def distributed(rgb, matrix, hull, negative, *, sparse=False):
    """Require agreement in several parts of the interior, away from blank margins."""
    a, b, mask = aligned(rgb, rgb, matrix, hull, negative)
    mask = cv.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    x, y, w, h = cv.boundingRect(mask)
    if min(w, h) < 12:
        return False
    gray = cv.cvtColor(b, cv.COLOR_RGB2GRAY)
    if sparse:
        # A long horizontal or vertical axis by itself is not evidence.
        ink = (gray < 220).astype(np.uint8)
        for kernel in ((1, w // 2), (h // 2, 1)):
            line = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones(kernel, np.uint8))
            mask[line > 0] = 0
    else:
        mask[(gray < 16) | (gray > 239)] = 0
    details = []
    for image in (a, b):
        value = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32)
        details.append(value - cv.GaussianBlur(value, (0, 0), 2))
    # Six-pixel shifts need not coincide with a repeating pattern's period.
    # Use detail here so a small shift along a long chart bar is less confounding.
    region = details[1][y : y + h, x : x + w]
    rx, ry = min(24, w // 4), min(24, h // 4)
    if max(rx, ry) > 3:
        scores = cv.matchTemplate(region, region[ry:-ry, rx:-rx], cv.TM_CCOEFF_NORMED)
        scores[ry - 3 : ry + 4, rx - 3 : rx + 4] = -1
        if scores.max() >= MAX_REPEAT:
            return False
    good = []
    for row in range(3):
        for col in range(3):
            block = np.s_[
                y + row * h // 3 : y + (row + 1) * h // 3, x + col * w // 3 : x + (col + 1) * w // 3
            ]
            valid = mask[block].astype(bool)
            if valid.sum() < max(32, valid.size * 0.20):
                continue
            left, right = (v[block][valid] for v in details)
            if min(left.std(), right.std()) >= 2 and correlation(left, right) >= 0.70:
                good.append((row, col))
    return len(good) >= 4


def translations(gray, boxes, scan):
    """Test similar-sized components with a small allowance for JPEG boundary noise."""
    if len(boxes) > MAX_TILES:
        return
    for (x, y, w, h), (u, v, s, t) in combinations(boxes, 2):
        if max(abs(w - s), abs(h - t)) > 6 or not (x + w <= u or y + h <= v or v + t <= y):
            continue
        scan.tile_pairs += 1
        pad = max(7, min(w, h) // 12)
        part = gray[y + pad : y + h - pad, x + pad : x + w - pad]
        if part.std() < 5:
            continue
        target = gray[v : v + t, u : u + s]
        peak, (dx, dy) = locate(target, part)
        if peak < MIN_TILE_LUMA:
            continue
        x1, y1 = u + dx, v + dy
        x2, y2 = x1 + part.shape[1] - 1, y1 + part.shape[0] - 1
        matrix = np.eye(2, 3, dtype=float)
        matrix[:, 2] = (x1 - x - pad, y1 - y - pad)
        hull = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.int32)
        yield matrix, hull


def find_panels(index: int, f: Features, rgb: np.ndarray) -> PanelScan:
    """All coordinates use the same scaled canvas as the between-file region search."""
    scan = PanelScan(feature_eligible=len(f.xy) >= 2 * MIN_INLIERS)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    boxes = tiles(gray)
    scan.tiles = len(boxes)
    candidates = []

    def consider(kind, matrix, hull, count=None, mirror=False, negative=False):
        if kind == "panel-wide":
            # Sparse search can find shared labels and axes. Test the intervening
            # data too, and require a large footprint on both sides.
            x, y, w, h = cv.boundingRect(hull)
            if min(w, h) < MIN_WIDE:
                return
            hull = np.array(
                [[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]], np.int32
            )
            a, b = outlines(matrix, hull)
            if (
                not separate(a, b)
                or np.ptp(a, axis=0).min() < MIN_WIDE - 1
                or a.min() < -1
                or np.any(a.max(axis=0) >= gray.shape[::-1])
            ):
                return
        scan.models += 1
        metrics = detail_metrics(rgb, rgb, matrix, hull, negative)
        if metrics is None:
            return
        actual, shifted = metrics
        if kind != "panel":
            if (
                actual < MIN_TILE_DETAIL
                or actual - shifted < 0.05
                or 1 - actual > 0.2 * (1 - shifted)
            ):
                return
        elif actual < MIN_DETAIL or actual - shifted < MIN_GAIN:
            return
        if not distributed(rgb, matrix, hull, negative, sparse=kind != "panel"):
            return
        candidates.append(
            Match(
                index,
                index,
                kind,
                mirror,
                negative,
                count,
                actual,
                shifted,
                matrix.tolist(),
                hull.tolist(),
            )
        )

    for matrix, hull in translations(gray, boxes, scan):
        consider("panel-tile", matrix, hull)

    def search(kind, xy, descriptors):
        labels = np.zeros(len(xy), np.int32)
        x, y = xy.T
        for n, (u, v, w, h) in enumerate(boxes, 1):
            labels[(x >= u) & (x < u + w) & (y >= v) & (y < v + h)] = n
        allowed = (
            np.subtract.outer(x, x) ** 2 + np.subtract.outer(y, y) ** 2 >= MIN_SEPARATION**2
        ).astype(np.uint8)
        for mirror, negative in VARIANTS:
            edges = list(links(xy, descriptors, allowed, mirror, negative))
            for matrix, hull, count in models(xy, edges, labels, mirror):
                consider(kind, matrix, hull, count, mirror, negative)

    if scan.feature_eligible:
        search("panel", f.xy, f.descriptors)
    if min(gray.shape) >= MIN_WIDE and max(gray.shape) >= 2 * MIN_WIDE:
        xy, descriptors = local_points(gray, None, MAX_POINTS)
        scan.wide_eligible = len(xy) >= 2 * MIN_INLIERS
        if scan.wide_eligible:
            search("panel-wide", xy, descriptors)

    # Prefer the full extent over a slightly higher-scoring subregion.
    def priority(m):
        return (-cv.contourArea(np.array(m.hull, np.int32)), -m.correlation)

    for candidate in sorted(candidates, key=priority):
        if not any(redundant(candidate, prior) for prior in scan.matches):
            scan.matches.append(candidate)
    return scan
