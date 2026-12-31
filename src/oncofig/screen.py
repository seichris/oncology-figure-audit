"""Screen one completed local snapshot without network access."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from math import comb
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from . import panels
from .features import (
    MAX_INDEX_POINTS,
    MAX_POINTS,
    MIN_INLIERS,
    decode,
    describe_pixels,
    identical,
    index_ranges,
    scaled,
    shortlist,
)
from .storage import Figure, digest, now, save
from .verify import MIN_CORRELATION, MIN_GAIN, Match, verify
from .window import (
    MAX_RESIDUAL_RATIO,
    MIN_DETAIL,
    MIN_NATIVE,
    MIN_NATIVE_GAIN,
    WindowCoverage,
    window_match,
)


def figures(manifest: dict) -> list[Figure]:
    if not manifest.get("complete") or manifest.get("errors"):
        raise ValueError("Incomplete snapshot. Resume fetch before screening.")
    items = [
        Figure(**f) for _, paper in sorted(manifest["articles"].items()) for f in paper["figures"]
    ]
    if not items:
        raise ValueError("Need one file for panels or at least two for between-file comparisons")
    return items


def pair_id(a: Figure, b: Figure) -> str:
    # Bind reviews to these exact sources and bytes, independent of file order.
    keys = sorted((f.article, f.source, f.sha256) for f in (a, b))
    return digest(repr(keys).encode())[:16]


def match_record(items: list[Figure], match: Match) -> dict:
    a, b = items[match.left], items[match.right]
    key = pair_id(a, b)
    if match.kind in panels.KINDS:
        # A figure can contain multiple separate occurrences. Bind each to both
        # footprints, independent of the figure's position in this run.
        regions = panels.outlines(np.array(match.matrix), np.array(match.hull))
        shapes = sorted(sorted(map(tuple, np.rint(r).astype(int).tolist())) for r in regions)
        key = digest(repr(("panel", key, shapes)).encode())[:16]
    return {"id": key, "within_article": a.article == b.article, **asdict(match)}


def compute_screen(folder: Path, *, workers: int = 2) -> dict:
    manifest_path = folder / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    items = figures(manifest)
    cv.setNumThreads(1)
    print(f"Extracting image features from {len(items)} figures", file=sys.stderr)

    def extract(index):
        rgb = decode(items[index].load(folder))
        features = describe_pixels(rgb, max_points=panels.MAX_PANEL_POINTS)
        scan = panels.find_panels(index, features, scaled(rgb))
        # Leave the original cross-file index and its memory budget unchanged.
        if len(features.xy) > MAX_POINTS:
            features.xy = features.xy[:MAX_POINTS].copy()
            features.descriptors = features.descriptors[:MAX_POINTS].copy()
        return features, scan

    with ThreadPoolExecutor(max_workers=workers) as pool:
        features, scans = map(list, zip(*pool.map(extract, range(len(items))), strict=True))
    exact = identical(features)
    groups = index_ranges(features)
    print(f"Searching for shared regions across {len(groups)} index blocks", file=sys.stderr)
    candidates = shortlist(features)
    matches = [Match(i, j, "pixel") for i, j in sorted(exact)]

    @lru_cache(maxsize=8)
    def image(index):
        return scaled(decode(items[index].load(folder)))

    print(f"Checking geometry and alignment of {len(candidates)} pairs", file=sys.stderr)
    for (i, j), variants in sorted(candidates.items()):
        if (i, j) not in exact:
            match = verify(i, j, variants, features, image)
            if match:
                matches.append(match)

    @lru_cache(maxsize=4)
    def native(index):
        return decode(items[index].load(folder))

    print("Checking for full images embedded at native scale", file=sys.stderr)
    accepted = {(m.left, m.right) for m in matches}

    def search_windows(i):
        counts = WindowCoverage()
        found = []
        for j in range(i + 1, len(items)):
            if (i, j) not in accepted:
                match = window_match(i, j, features, native, counts)
                if match is not None:
                    found.append(match)
        return counts, found

    windows = WindowCoverage()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for counts, found in pool.map(search_windows, range(len(items))):
            windows.compared += counts.compared
            windows.refined += counts.refined
            matches.extend(found)
    pairs = [match_record(items, m) for m in matches]
    panel_matches = [m for scan in scans for m in scan.matches]
    pairs.extend(match_record(items, m) for m in panel_matches)
    if len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("Ambiguous review identifiers. Check the source records and regions.")

    n_active = sum(bool(len(f.xy)) for f in features)
    n_exact = sum(f.pixel_hash is not None for f in features)
    results = {
        "screened_at": now(),
        "manifest_sha256": digest(raw),
        "versions": {
            "oncofig": version("oncology-figure-audit"),
            "opencv": cv.__version__,
            "numpy": np.__version__,
            "pillow": Image.__version__,
        },
        "settings": {
            "max_points": MAX_POINTS,
            "max_index_points": MAX_INDEX_POINTS,
            "min_inliers": MIN_INLIERS,
            "min_correlation": MIN_CORRELATION,
            "min_gain": MIN_GAIN,
            "min_native": MIN_NATIVE,
            "min_native_detail": MIN_DETAIL,
            "min_native_gain": MIN_NATIVE_GAIN,
            "max_residual_ratio": MAX_RESIDUAL_RATIO,
            "panels": {
                "max_points": panels.MAX_PANEL_POINTS,
                "min_detail": panels.MIN_DETAIL,
                "min_gain": panels.MIN_GAIN,
                "min_separation": panels.MIN_SEPARATION,
                "min_tile": panels.MIN_TILE,
                "max_tiles": panels.MAX_TILES,
                "min_tile_detail": panels.MIN_TILE_DETAIL,
                "min_tile_luminance": panels.MIN_TILE_LUMA,
                "max_repeat": panels.MAX_REPEAT,
                "min_wide": panels.MIN_WIDE,
            },
        },
        "coverage": {
            "articles_with_figures": len({f.article for f in items}),
            "figures": len(items),
            "possible_pairs": comb(len(items), 2),
            "pixel_indexed": n_exact,
            "region_indexed": n_active,
            "region_pairs": comb(n_active, 2),
            "shortlisted": len(candidates),
            "index_blocks": len(groups),
            "same_pixels": len(exact),
            "native_indexed": sum(f.preview is not None for f in features),
            "native_compared": windows.compared,
            "native_refined": windows.refined,
            "native_matches": len(matches) - len(accepted),
            "file_matches": len(matches),
            "panel_feature_files": sum(s.feature_eligible for s in scans),
            "panel_wide_files": sum(s.wide_eligible for s in scans),
            "panel_tile_files": sum(s.tile_pairs > 0 for s in scans),
            "panel_tile_limit": sum(s.tiles > panels.MAX_TILES for s in scans),
            "panel_tile_pairs": sum(s.tile_pairs for s in scans),
            "panel_eligible": sum(s.eligible for s in scans),
            "panel_models": sum(s.models for s in scans),
            "panel_files": sum(bool(s.matches) for s in scans),
            "panel_matches": len(panel_matches),
            "panel_tile_matches": sum(m.kind == "panel-tile" for m in panel_matches),
            "panel_wide_matches": sum(m.kind == "panel-wide" for m in panel_matches),
            "review_pairs": len(pairs),
        },
        "panel_scans": [
            {
                "feature_eligible": s.feature_eligible,
                "wide_eligible": s.wide_eligible,
                "tiles": s.tiles,
                "tile_pairs": s.tile_pairs,
                "models": s.models,
                "matches": len(s.matches),
            }
            for s in scans
        ],
        "no_region_features": [i for i, f in enumerate(features) if not len(f.xy)],
        "no_pixel_hash": [i for i, f in enumerate(features) if not f.pixel_hash],
        "no_native_preview": [i for i, f in enumerate(features) if f.preview is None],
        "pairs": pairs,
    }
    if manifest_path.read_bytes() != raw:
        raise ValueError("Snapshot changed during screening")
    return results


def screen(folder: Path, *, workers: int = 2) -> dict:
    results = compute_screen(folder, workers=workers)
    save(folder / "screen.json", results)
    return results
