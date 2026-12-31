from dataclasses import asdict

import cv2 as cv
import numpy as np
import pytest

from oncofig.controls import CASES, calibrate, encode, make_controls, texture
from oncofig.features import VARIANTS, describe, scaled, shortlist, transform
from oncofig.report import report
from oncofig.review import current, history, record
from oncofig.screen import figures, pair_id, screen
from oncofig.storage import Figure, digest, read, save, write
from oncofig.verify import score


@pytest.mark.parametrize(("mirror", "negative"), VARIANTS)
def test_descriptor_permutation_matches_opencv_pixels(mirror, negative):
    img = cv.cvtColor(texture(7), cv.COLOR_RGB2GRAY)
    x, y, angle = 165, 127, 45
    sift = cv.SIFT_create()
    _, original = sift.compute(img, [cv.KeyPoint(x, y, 5, angle)])
    if mirror:
        img = img[:, ::-1]
        x = img.shape[1] - 1 - x
        angle = 180 - angle
    if negative:
        img = 255 - img
        angle += 180
    _, expected = sift.compute(img, [cv.KeyPoint(x, y, 5, angle % 360)])
    np.testing.assert_allclose(transform(original, mirror, negative), expected, atol=1)
    np.testing.assert_array_equal(
        transform(transform(original, mirror, negative), mirror, negative), original
    )


def test_control_pipeline_includes_each_transform_and_no_unrelated_pairs(tmp_path):
    result = calibrate(tmp_path, seed=2024, repeats=1)
    assert result["detected"] == result["planted"] == len(CASES)
    assert result["unexpected"] == 0
    assert result["other_pairs"] == 146
    expected = read(tmp_path / "expected.json")
    first = current(tmp_path)
    for pair in first["pairs"]:
        case = expected[pair["id"]]
        assert pair["mirror"] == ("mirror" in case)
        assert pair["negative"] == ("negative" in case)
        assert (pair["kind"] == "pixel") == (case == "exact")
    # Same scientific decisions when feature extraction is serial.
    assert screen(tmp_path, workers=1)["pairs"] == first["pairs"]
    html = report(tmp_path).read_text()
    assert "7 of 7 planted" in html and "data:image/jpeg;base64," in html
    assert "<script" not in html and "default-src 'none'" in html


def test_repeated_pattern_fails_shifted_control():
    img = np.tile(texture(99, size=6), (32, 32, 1))
    hull = np.array([[10, 10], [180, 10], [180, 180], [10, 180]], np.int32)
    matrix = np.eye(2, 3, dtype=np.float64)
    assert score(img, img, matrix, hull, False) is None
    other = texture(4, size=192)
    assert score(other, img, matrix, hull, False) is None
    assert score(other, other, matrix, hull, False)[0] > 0.99


def test_empty_images_and_low_detail_do_not_generate_pairs():
    plain = describe(encode(np.full((128, 128, 3), 255, np.uint8)))
    assert not len(plain.xy)
    assert plain.pixel_hash is None
    assert shortlist([plain, plain]) == {}
    assert scaled(np.zeros((1, 2048, 3), np.uint8)).shape == (1, 1024, 3)


def mock_snapshot(folder, *, same):
    # Sparse geometric marks have a full-pixel identity but no photographic features.
    pixels = np.full((120, 120, 3), 255, np.uint8)
    pixels[20:40, 20:60] = 0
    articles = {}
    for i in range(2):
        data = encode(pixels if i == 0 or same else np.rot90(pixels))
        article = f"PMC1{i}.2"
        fig = Figure(article, "<figure>", "<script>alert(1)</script>", f"source{i}", digest(data))
        write(fig.path(folder), data)
        articles[article] = {
            "status": "included",
            "version": article,
            "figures": [asdict(fig)],
            "unavailable": 0,
        }
    save(
        folder / "manifest.json",
        {
            "complete": True,
            "articles": articles,
            "hits": 2,
            "exclusions": {},
            "config": {"query": "safe <script> query"},
        },
    )


def test_private_review_is_scoped_escaped_and_preserves_history(tmp_path):
    mock_snapshot(tmp_path, same=True)
    result = screen(tmp_path)
    a, b = figures(read(tmp_path / "manifest.json"))
    identifier = result["pairs"][0]["id"]
    assert identifier == pair_id(b, a) == pair_id(a, b)
    assert result["pairs"][0]["kind"] == "pixel"
    assert result["coverage"]["region_indexed"] == 0
    assert result["coverage"]["same_pixels"] == 1
    assert result["no_region_features"] == [0, 1]
    with pytest.raises(ValueError):
        record(tmp_path, "unknown", "explained", "reason")
    with pytest.raises(ValueError):
        record(tmp_path, identifier, "explained", "  ")
    record(tmp_path, identifier, "needs-context", "See the caption")
    record(tmp_path, identifier, "reopen", "<img src=bad> More context")
    assert len(history(tmp_path)) == 2
    html = report(tmp_path).read_text()
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "&lt;img src=bad&gt;" in html and "<img src=bad>" not in html
    assert "https://pmc.ncbi.nlm.nih.gov/articles/PMC10/" in html
    assert "See the caption" not in html
    write(a.path(tmp_path), b"corruption")
    with pytest.raises(ValueError, match="Image changed"):
        screen(tmp_path)
    save(tmp_path / "manifest.json", {"complete": False})
    with pytest.raises(ValueError, match="snapshot changed"):
        report(tmp_path)


def test_empty_queue_is_explicit_about_limitations(tmp_path):
    mock_snapshot(tmp_path, same=False)
    assert not screen(tmp_path)["pairs"]
    assert "cannot rule out overlap" in report(tmp_path).read_text()


def test_refuse_incomplete_and_underpowered_inputs(tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        figures({"complete": False})
    with pytest.raises(ValueError, match="at least two"):
        figures({"complete": True, "articles": {}})
    save(tmp_path / "study.json", {})
    with pytest.raises(ValueError, match="literature snapshot"):
        make_controls(tmp_path, 1, 1)


def test_ai_notes_cannot_advance_review_and_changed_evidence_is_separate(tmp_path):
    mock_snapshot(tmp_path, same=True)
    results = screen(tmp_path)
    key = results["pairs"][0]["id"]
    record(tmp_path, key, "ai-note", "Likely template")
    html = report(tmp_path).read_text()
    assert "Likely template" in html and ">unreviewed<" in html
    record(tmp_path, key, "needs-context", "Check source")
    record(tmp_path, key, "ai-note", "New observation")
    html = report(tmp_path).read_text()
    assert "New observation" in html and "Check source" in html and ">needs-context<" in html
    assert "Likely template" not in html
    results["pairs"][0]["correlation"] = 0.7
    save(tmp_path / "screen.json", results)
    html = report(tmp_path).read_text()
    assert "New observation" not in html and "Check source" not in html
    assert len(history(tmp_path)) == 3


def test_probe_runs_in_memory_without_changing_review_data(tmp_path):
    from oncofig.probe import probe

    make_controls(tmp_path, 95, 1)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    stored = {p.name for p in (tmp_path / "images").iterdir()}
    data = probe(tmp_path, 2)
    assert data["per_case"] == 2 and len(data["trials"]) == 4
    assert {t["mode"] for t in data["trials"]} == {"jpeg", "center-crop"}
    assert all(sum(counts.values()) == 2 for counts in data["totals"].values())
    assert len({t["source_index"] for t in data["trials"]}) == 4
    assert (tmp_path / "probe-0-2-center-crop.json").exists()
    assert stored == {p.name for p in (tmp_path / "images").iterdir()}
    assert not (tmp_path / "screen.json").exists()
    for name, value in original.items():
        assert (tmp_path / name).read_bytes() == value
    with pytest.raises(ValueError, match="twice"):
        probe(tmp_path, 100)


def test_recovery_table_only_uses_its_own_snapshot(tmp_path):
    from oncofig.report import recovery_checks

    result = {
        "manifest_sha256": "a",
        "measured_at": "2026-01-19",
        "per_case": 4,
        "offset": 8,
        "totals": {"jpeg": {"region": 1, "window": 2, "verification_miss": 1}},
    }
    save(tmp_path / "probe-8-4-center-crop.json", result)
    assert not recovery_checks(tmp_path, "b")
    table = recovery_checks(tmp_path, "a")
    assert "9 to 16" in table and "3 / 4" in table


def test_retrieval_merges_neighbors_across_blocks_before_voting(monkeypatch):
    import oncofig.features as retrieval

    a, b, c = [describe(encode(texture(seed, 112))) for seed in range(3)]
    monkeypatch.setattr(retrieval, "MAX_INDEX_POINTS", min(len(f.xy) for f in (a, b, c)))
    assert len(retrieval.index_ranges([a, b, c, a])) == 4
    pairs = shortlist([a, b, c, a])
    assert (False, False) in pairs[0, 3]
    assert shortlist([a, b, c, a], query_ids={0, 3})[0, 3] == pairs[0, 3]
    assert (0, 3) not in shortlist([a, b, c, a], query_ids={1, 2})
    assert (0, 1) not in pairs and (0, 2) not in pairs
    # A perfect tie across files is ambiguous. Per-block votes would accept both.
    assert not shortlist([a, a, a])
    assert not shortlist([a, a, a], query_ids={0, 2})
    owners, distances = retrieval.combine_neighbors(
        (np.array([[2, 2, 3, 3, 5, 5]]), np.array([[0.0, 1.0, 3.0, 5.0, 8.0, 9.0]])),
        np.array([[1, 1, 1, 6, 6, 6]]),
        np.array([[0.5, 2.0, 4.0, 6.0, 7.0, 8.0]]),
    )
    np.testing.assert_array_equal(owners, [[2, 1, 2, 1, 3, 1]])
    np.testing.assert_array_equal(distances, [[0, 0.5, 1, 2, 3, 4]])
