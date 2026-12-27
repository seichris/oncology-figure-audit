"""Screen one completed local snapshot without network access."""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from itertools import combinations
from math import comb
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .features import MAX_POINTS, MIN_INLIERS, decode, describe, identical, scaled, shortlist
from .storage import Figure, digest, now, read, save
from .verify import MIN_CORRELATION, MIN_GAIN, Match, verify
from .window import MAX_RESIDUAL_RATIO, MIN_DETAIL, MIN_NATIVE, MIN_NATIVE_GAIN, window_match


def figures(manifest: dict) -> list[Figure]:
    if not manifest.get("complete") or manifest.get("errors"):
        raise ValueError("Incomplete snapshot. Resume fetch before screening.")
    items = [
        Figure(**f) for _, paper in sorted(manifest["articles"].items()) for f in paper["figures"]
    ]
    if len(items) < 2:
        raise ValueError("Need at least two figure files")
    return items


def pair_id(a: Figure, b: Figure) -> str:
    # Bind reviews to these exact sources and bytes, independent of file order.
    keys = sorted((f.article, f.source, f.sha256) for f in (a, b))
    return digest(repr(keys).encode())[:16]


def screen(folder: Path, *, workers: int = 2) -> dict:
    manifest_path = folder / "manifest.json"
    manifest = read(manifest_path)
    items = figures(manifest)
    cv.setNumThreads(1)
    print(f"Extracting image features from {len(items)} figures", file=sys.stderr)

    def extract(fig):
        return describe(fig.load(folder))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        features = list(pool.map(extract, items))
    exact = identical(features)
    print("Searching for shared regions", file=sys.stderr)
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
    for i, j in combinations(range(len(items)), 2):
        if (i, j) not in accepted:
            match = window_match(i, j, features, native)
            if match:
                matches.append(match)
    pairs = []
    for match in matches:
        a, b = items[match.left], items[match.right]
        pairs.append(
            {"id": pair_id(a, b), "within_article": a.article == b.article, **asdict(match)}
        )

    n_active = sum(bool(len(f.xy)) for f in features)
    n_exact = sum(f.pixel_hash is not None for f in features)
    results = {
        "screened_at": now(),
        "manifest_sha256": digest(manifest_path.read_bytes()),
        "versions": {
            "oncofig": version("oncology-figure-audit"),
            "opencv": cv.__version__,
            "numpy": np.__version__,
            "pillow": Image.__version__,
        },
        "settings": {
            "max_points": MAX_POINTS,
            "min_inliers": MIN_INLIERS,
            "min_correlation": MIN_CORRELATION,
            "min_gain": MIN_GAIN,
            "min_native": MIN_NATIVE,
            "min_native_detail": MIN_DETAIL,
            "min_native_gain": MIN_NATIVE_GAIN,
            "max_residual_ratio": MAX_RESIDUAL_RATIO,
        },
        "coverage": {
            "articles_with_figures": len({f.article for f in items}),
            "figures": len(items),
            "possible_pairs": comb(len(items), 2),
            "pixel_indexed": n_exact,
            "region_indexed": n_active,
            "region_pairs": comb(n_active, 2),
            "shortlisted": len(candidates),
            "same_pixels": len(exact),
            "native_indexed": sum(f.preview is not None for f in features),
            "native_matches": len(matches) - len(accepted),
            "review_pairs": len(matches),
        },
        "no_region_features": [i for i, f in enumerate(features) if not len(f.xy)],
        "no_pixel_hash": [i for i, f in enumerate(features) if not f.pixel_hash],
        "pairs": pairs,
    }
    save(folder / "screen.json", results)
    return results
