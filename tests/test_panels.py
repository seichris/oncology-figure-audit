from dataclasses import asdict

import cv2 as cv
import numpy as np
import pytest

from oncofig.controls import encode, texture
from oncofig.features import MAX_POINTS, decode, describe, describe_pixels, scaled
from oncofig.panels import MAX_PANEL_POINTS, find_panels, outlines, separate
from oncofig.plates import NEGATIVE, POSITIVE, calibrate_plates, chart, corresponds, plate
from oncofig.report import report
from oncofig.review import history, record
from oncofig.screen import match_record, screen
from oncofig.storage import Figure, digest, read, save, write


def find(raw):
    rgb = decode(raw)
    features = describe_pixels(rgb, max_points=MAX_PANEL_POINTS)
    return find_panels(0, features, scaled(rgb))


@pytest.mark.parametrize("case", POSITIVE + NEGATIVE)
def test_invented_plates_require_correct_location_and_orientation(case):
    pixels, truth = plate(2024, case)
    raw = encode(pixels, case not in {"exact", "periodic", "flat", "three-copies"})
    scan = find(raw)
    assert len(scan.matches) == len(truth)
    for match in scan.matches:
        assert match.left == match.right == 0
        assert separate(*outlines(np.array(match.matrix), np.array(match.hull)))
        pair = asdict(match)
        region = next(t for t in truth if corresponds(pair, t))
        truth.remove(region)
        assert not corresponds({**pair, "negative": not match.negative}, region)
        assert not corresponds({**pair, "matrix": np.eye(2, 3).tolist()}, region)
        if case == "sparse-chart":
            assert match.kind in {"panel-tile", "panel-wide"}
    assert not truth


def test_single_file_report_and_independent_review_ids(tmp_path):
    pixels, _ = plate(5, "two-pairs")
    raw = encode(pixels, True)
    fig = Figure("PMC1234.1", "Two <tiles>", "<script>unsafe</script>", "invented", digest(raw))
    write(fig.path(tmp_path), raw)
    paper = {
        "status": "included",
        "version": fig.article,
        "figures": [asdict(fig)],
        "unavailable": 0,
    }
    save(
        tmp_path / "manifest.json",
        {
            "complete": True,
            "articles": {"example": paper},
            "config": {"query": "safe"},
            "hits": 1,
            "exclusions": {},
        },
    )
    result = screen(tmp_path, workers=1)
    first, second = result["pairs"]
    coverage = result["coverage"]
    assert coverage["possible_pairs"] == coverage["file_matches"] == 0
    assert coverage["review_pairs"] == coverage["panel_matches"] == 2
    assert coverage["panel_files"] == coverage["panel_eligible"] == 1
    assert first["id"] != second["id"]
    record(tmp_path, first["id"], "ai-note", "Inspect only this region")
    html = report(tmp_path).read_text()
    assert html.count(">unreviewed<") == 2 and html.count("Inspect only this region") == 1
    assert html.count("Gold at (") == html.count("Cyan at (") == 2
    assert "Gold region · Aligned to cyan" in html
    assert "Within one figure" in html and "skip repetitions" not in html
    assert "<script>" not in html and html.count("&lt;script&gt;") == 2
    assert screen(tmp_path, workers=2)["pairs"] == result["pairs"]
    assert len(history(tmp_path)) == 1
    match = find(raw).matches[0]
    assert match_record([fig], match)["id"] == first["id"]


def test_no_self_identity_or_empty_detail_and_unchanged_file_index():
    for image in (texture(55), np.zeros((92, 86, 3), np.uint8), np.zeros((1, 2000, 3), np.uint8)):
        assert not find(encode(image)).matches
    image, _ = plate(17, "jpeg")
    raw = encode(image, True)
    a = describe(raw)
    b = describe_pixels(decode(raw), max_points=MAX_PANEL_POINTS)
    assert len(b.xy) > MAX_POINTS
    np.testing.assert_array_equal(a.xy, b.xy[:MAX_POINTS])
    np.testing.assert_array_equal(a.descriptors, b.descriptors[:MAX_POINTS])


def test_repeated_period_exceeds_shift_and_one_short_axis():
    for period in (6, 8, 10, 11):
        y, x = np.indices((174, 178))
        field = np.where((x // period + y // period) % 2, 80, 183).astype(np.uint8)
        row = np.hstack((field, np.full((174, 19), 255, np.uint8), field))
        assert not find(encode(cv.cvtColor(row, cv.COLOR_GRAY2RGB))).matches


def test_panel_score_retains_misses_and_separates_file_pairs(tmp_path):
    from oncofig.plates import evaluate_plates

    totals = calibrate_plates(tmp_path, seed=2024, repeats=1)
    assert totals["planted"] == 15 and totals["negative_figures"] == len(NEGATIVE)
    html = report(tmp_path).read_text()
    assert "planted panel overlaps localized" in html and "distractor figures flagged" in html
    result = read(tmp_path / "screen.json")
    result["pairs"] = [m for m in result["pairs"] if m["left"] != m["right"]]
    failed = evaluate_plates(tmp_path, result)
    assert failed["detected"] == failed["extra_regions"] == 0
    assert sum(len(t["missed"]) for t in failed["trials"]) == 15
    save(tmp_path / "study.json", {})
    with pytest.raises(ValueError, match="literature snapshot"):
        calibrate_plates(tmp_path, 0, 1)


def test_component_fallback_without_large_region_support():
    im = chart(np.random.default_rng(2024), 184)
    a = cv.resize(im, (72, 72), interpolation=cv.INTER_AREA)
    row = np.hstack([a, np.full((72, 18, 3), 255, np.uint8), a])
    scan = find(encode(row))
    assert scan.tile_pairs == 1 and not scan.wide_eligible
    (m,) = scan.matches
    assert m.kind == "panel-tile" and m.inliers is None
    np.testing.assert_array_equal(np.array(m.matrix)[:, 2], [90, 0])


def test_panel_probe_uses_distinct_sources_and_leaves_prior_results_alone(tmp_path):
    from oncofig.controls import make_controls
    from oncofig.probe import panel_probe
    from oncofig.report import recovery_checks

    make_controls(tmp_path, 398, 1)
    original = {x: x.read_bytes() for x in tmp_path.rglob("*") if x.is_file()}
    trial = panel_probe(tmp_path, 2, 1, random_crop=True)
    assert len(trial["trials"]) == 6
    assert len({t["source_index"] for t in trial["trials"]}) == 6
    assert all(t["plate_sha256"] and t["truth"] and t["scan"] for t in trial["trials"])
    assert "panel-resize" in recovery_checks(tmp_path, trial["manifest_sha256"])
    assert not recovery_checks(tmp_path, "wrong")
    assert set(x for x in tmp_path.rglob("*") if x.is_file()) - original.keys() == {
        tmp_path / "panel-probe-1-2-offset-crop.json"
    }
    for x, raw in original.items():
        assert x.read_bytes() == raw
    with pytest.raises(ValueError, match="three distinct"):
        panel_probe(tmp_path, 10, 1)


def test_panel_probe_distinguishes_wide_search_misses_from_missing_support(tmp_path, monkeypatch):
    from oncofig.controls import make_controls
    from oncofig.panels import PanelScan
    from oncofig.probe import panel_probe

    make_controls(tmp_path, 877, 1)
    scans = iter(
        [PanelScan(), PanelScan(wide_eligible=True), PanelScan(wide_eligible=True, models=1)]
    )
    monkeypatch.setattr("oncofig.probe.find_panels", lambda *_: next(scans))
    result = panel_probe(tmp_path, 1, 0)
    assert [trial["outcome"] for trial in result["trials"]] == [
        "insufficient_support",
        "no_model",
        "verification_or_location_miss",
    ]
