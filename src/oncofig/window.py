"""Translation-only fallback for whole images and native-scale crops with few keypoints."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .features import STRIDE, Features
from .verify import Match, detail_metrics

MIN_NATIVE = 0.98
MIN_DETAIL = 0.92
MIN_NATIVE_GAIN = 0.02
MAX_RESIDUAL_RATIO = 0.20


@dataclass
class WindowCoverage:
    compared: int = 0
    refined: int = 0


def locate(search: np.ndarray, template: np.ndarray) -> tuple[float, tuple[int, int]]:
    values = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
    _, peak, _, location = cv.minMaxLoc(values)
    return peak, location


def window_match(
    i: int,
    j: int,
    items: list[Features],
    image: Callable[[int], np.ndarray],
    counts: WindowCoverage | None = None,
) -> Match | None:
    """One file must fit entirely inside the other without rotation or resampling."""
    big, small = sorted((i, j), key=lambda k: items[k].shape, reverse=True)
    full, part = items[big], items[small]
    height, width = full.shape
    h, w = part.shape
    if w > width or w * h < 0.10 * width * height or part.preview is None or full.preview is None:
        return None
    if counts is not None:
        counts.compared += 1
    coarse, (x, y) = locate(full.preview, part.preview)
    if coarse < 0.50:
        return None
    if counts is not None:
        counts.refined += 1
    # Search a small native-resolution neighborhood around the best block alignment.
    left, top = max(0, (x - 1) * STRIDE), max(0, (y - 1) * STRIDE)
    search = image(big)[top : (y + 1) * STRIDE + h, left : (x + 1) * STRIDE + w]
    peak, (dx, dy) = locate(
        cv.cvtColor(search, cv.COLOR_RGB2GRAY), cv.cvtColor(image(small), cv.COLOR_RGB2GRAY)
    )
    if peak < MIN_NATIVE:
        return None
    x, y = left + dx, top + dy
    offset = np.array([x, y], np.int32)
    matrix = np.eye(2, 3, dtype=np.float64)
    matrix[:, 2] = offset if big == j else -offset
    hull = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.int32)
    if big == j:
        hull += offset
    check = detail_metrics(image(i), image(j), matrix, hull, False)
    if check is None:
        return None
    # Long edges can agree even after a shift parallel to them. Require a fivefold
    # reduction in residual disagreement as well as an absolute gain over the shift.
    actual, shifted = check
    if (
        actual < MIN_DETAIL
        or actual - shifted < MIN_NATIVE_GAIN
        or 1 - actual > MAX_RESIDUAL_RATIO * (1 - shifted)
    ):
        return None
    return Match(
        i,
        j,
        "window",
        correlation=actual,
        shifted=shifted,
        matrix=matrix.tolist(),
        hull=hull.tolist(),
    )
