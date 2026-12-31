"""Reproduce a frozen collection and screen offline. Summaries contain counts by year."""

import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .corpus import collect, search_url, select
from .network import Source
from .review import current
from .screen import compute_screen, figures
from .storage import digest, now, read, save


def replay_collection(folder: Path, manifest: dict):
    """Use cached bytes only. Missing objects must never trigger repairs here."""
    if manifest.get("synthetic") or not manifest.get("complete") or manifest.get("errors"):
        raise ValueError("Verification needs a complete literature snapshot")
    spec = read(folder / "study.json")
    config = spec["config"]
    if config != manifest["config"] or spec["started_at"] != manifest["started_at"]:
        raise ValueError("Study definition does not match the manifest")
    archive = Source(None, folder / "cache")
    raw = archive.get(search_url(config))
    if digest(raw) != manifest["search_sha256"]:
        raise ValueError("Search response has changed")
    payload = json.loads(raw)
    ids, exclusions = select(payload, config["max_records"])
    if (
        ids != sorted(manifest["articles"])
        or manifest["hits"] != payload["hitCount"]
        or dict(exclusions) != manifest["exclusions"]
    ):
        raise ValueError("Selection could not be reproduced")

    rows = defaultdict(Counter)
    years = {}
    window = re.search(r"FIRST_PDATE:\[(\d{4}-\d\d-\d\d) TO (\d{4}-\d\d-\d\d)\]", config["query"])
    if window:
        for year in range(int(window[1][:4]), int(window[2][:4]) + 1):
            rows[str(year)]["hits"] = 0
    for hit in payload["resultList"]["result"]:
        published = hit.get("firstPublicationDate")
        year = "unknown"
        if published:
            year = str(date.fromisoformat(published).year)
            if window and not window[1] <= published <= window[2]:
                raise ValueError("Search returned a publication outside the study window")
        rows[year]["hits"] += 1
        key = hit.get("pmcid")
        if key in manifest["articles"] and years.setdefault(key, year) != year:
            raise ValueError("Ambiguous publication year for a selected record")
    by_version = {}
    for pmcid in ids:
        paper = collect(archive, folder, pmcid)
        if paper != manifest["articles"][pmcid]:
            raise ValueError("Archive replay differs from the frozen article record")
        year = years[pmcid]
        by_version[paper["version"]] = year
        row = rows[year]
        row["selected"] += 1
        row[paper["status"]] += 1
        row["files"] += len(paper["figures"])
        row["unavailable"] += paper["unavailable"]
    for row in rows.values():
        row["excluded_search"] = row["hits"] - row["selected"]
    return rows, by_version


def yearly_counts(manifest, result, rows, by_version):
    items = figures(manifest)
    years = [by_version[f.article] for f in items]
    excluded = {
        "pixel_indexed": set(result["no_pixel_hash"]),
        "region_indexed": set(result["no_region_features"]),
        "native_indexed": set(result["no_native_preview"]),
    }
    for index, year in enumerate(years):
        row = rows[year]
        for field, skipped in excluded.items():
            row[field] += int(index not in skipped)
        scan = result["panel_scans"][index]
        row["panel_eligible"] += int(
            scan["feature_eligible"] or scan["wide_eligible"] or scan["tile_pairs"] > 0
        )
        row["panel_files"] += int(scan["matches"] > 0)
        row["panel_matches"] += scan["matches"]
    comparisons = Counter()
    for pair in result["pairs"]:
        if pair["left"] != pair["right"]:
            key = sorted([years[pair["left"]], years[pair["right"]]])
            comparisons[" / ".join(key)] += 1
    totals = Counter()
    for row in rows.values():
        totals.update(row)
    for key in [*excluded, "panel_eligible", "panel_files", "panel_matches"]:
        if totals[key] != result["coverage"][key]:
            raise ValueError("Annual coverage does not reconcile with the screen")
    if (
        totals["files"] != len(items)
        or totals["hits"] != manifest["hits"]
        or totals["included"] != result["coverage"]["articles_with_figures"]
        or sum(comparisons.values()) + totals["panel_matches"] != len(result["pairs"])
    ):
        raise ValueError("Annual totals do not reconcile")
    return {
        "by_year": dict(rows),
        "file_matches_by_year_pair": dict(comparisons),
        "totals": dict(totals),
    }


def verify_run(folder: Path, *, workers: int = 1) -> dict:
    """Recompute without replacing the evidence, review history or stored screen."""
    manifest = read(folder / "manifest.json")
    raw = (folder / "screen.json").read_bytes()
    result = current(folder)
    rows, versions = replay_collection(folder, manifest)
    rerun = compute_screen(folder, workers=workers)
    for key in result.keys() | rerun.keys():
        if key != "screened_at" and result.get(key) != rerun.get(key):
            raise ValueError(f"Screen could not be reproduced ({key}). The original is unchanged.")
    if (folder / "screen.json").read_bytes() != raw:
        raise ValueError("Screen changed during verification")
    summary = {
        "verified_at": now(),
        "screen_sha256": digest(raw),
        "manifest_sha256": result["manifest_sha256"],
        **yearly_counts(manifest, result, rows, versions),
    }
    save(folder / "coverage.json", summary)
    return summary
