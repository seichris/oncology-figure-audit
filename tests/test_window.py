from dataclasses import asdict

import cv2 as cv
import numpy as np
import pytest

from oncofig.controls import encode
from oncofig.features import decode, describe
from oncofig.report import report
from oncofig.screen import screen
from oncofig.storage import Figure, digest, save, write
from oncofig.window import window_match


def sparse_chart(seed):
    a = np.full((327, 421, 3), 255, np.uint8)
    rng = np.random.default_rng(seed)
    for x in range(12, 412, 20):
        y = int(rng.integers(30, 250))
        cv.rectangle(a, (x, y), (x + 8, 302), (0, 0, 0), -1)
    return a


@pytest.mark.parametrize("reverse", [False, True])
def test_native_window_matches_sparse_unaligned_crops_in_both_orders(tmp_path, reverse):
    original = sparse_chart(103)
    parts = [encode(original), encode(original[47:243, 83:305], jpeg=True)]
    if reverse:
        parts.reverse()
    articles = {}
    for i, raw in enumerate(parts):
        article = f"PMC9{i}.1"
        fig = Figure(article, "Plot", "Sample", f"source{i}", digest(raw))
        write(fig.path(tmp_path), raw)
        articles[article] = {
            "status": "included",
            "version": article,
            "figures": [asdict(fig)],
            "unavailable": 0,
        }
    save(
        tmp_path / "manifest.json",
        {
            "complete": True,
            "articles": articles,
            "hits": 2,
            "exclusions": {},
            "config": {"query": "synthetic chart"},
        },
    )
    result = screen(tmp_path)
    assert result["coverage"]["region_indexed"] == 0
    assert result["coverage"]["native_matches"] == 1
    pair = result["pairs"][0]
    assert pair["kind"] == "window" and pair["inliers"] is None
    assert np.array_equal(
        np.array(pair["matrix"])[:, 2], np.array([83, 47]) * (1 if reverse else -1)
    )
    assert "Native-scale copy candidate" in report(tmp_path).read_text()


def test_similar_chart_design_different_values_and_blank_are_rejected():
    raw = [
        encode(sparse_chart(1)),
        encode(sparse_chart(2)),
        encode(np.full((327, 421, 3), 255, np.uint8)),
    ]
    items = [describe(r) for r in raw]
    assert window_match(0, 1, items, lambda k: decode(raw[k])) is None
    assert window_match(0, 2, items, lambda k: decode(raw[k])) is None


def test_periodic_crop_with_ambiguous_alignment_does_not_pass_native_check():
    tile = np.random.default_rng(92).integers(0, 255, (6, 6, 3), dtype=np.uint8)
    pattern = np.tile(tile, (61, 51, 1))
    images = [pattern, pattern[24:264, 12:246]]
    features = [describe(encode(pixels)) for pixels in images]
    assert all(f.preview is not None for f in features)
    assert window_match(0, 1, features, images.__getitem__) is None
