"""Portable offline review sheet. All article content is escaped and images are re-encoded."""

import re
from base64 import b64encode
from collections import Counter
from html import escape
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .features import decode, scaled
from .panels import KINDS, outlines
from .review import current, evidence, history
from .screen import figures
from .storage import Figure, digest, read, write_chunks
from .verify import aligned


def thumbnail(rgb: np.ndarray, alt: str) -> str:
    img = Image.fromarray(rgb)
    img.thumbnail((540, 540), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    img.save(buffer, "JPEG", quality=89)
    data = b64encode(buffer.getvalue()).decode()
    return f'<img loading="lazy" alt="{escape(alt)}" src="data:image/jpeg;base64,{data}">'


def context(fig: Figure, rgb: np.ndarray, side: str, hull: np.ndarray | None, second=None) -> str:
    image = rgb.copy()
    for outline, ink in ((hull, (255, 207, 69)), (second, (0, 225, 238))):
        if outline is None:
            continue
        for color, thickness in (((0, 0, 0), 6), (ink, 3)):
            cv.polylines(
                image, [np.rint(outline).astype(np.int32)], True, color, thickness, cv.LINE_AA
            )
    article = escape(fig.article)
    if re.fullmatch(r"PMC[0-9]+\.[0-9]+", fig.article):
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{fig.article.split('.')[0]}/"
        article = f'<a href="{url}" rel="noreferrer noopener" target="_blank">{article}</a>'
    return (
        f"<div>{thumbnail(image, 'Context for ' + side)}"
        f"<strong>{side} · {article} · {escape(fig.label)}</strong>"
        f"<p>{escape(fig.caption) or 'No caption in the snapshot.'}</p></div>"
    )


def comparison(folder: Path, pair: dict, items: list[Figure]) -> str:
    a, b = items[pair["left"]], items[pair["right"]]
    panel = pair["kind"] in KINDS
    aa = decode(a.load(folder))
    bb = aa if panel else decode(b.load(folder))
    if pair["kind"] != "window":
        aa = scaled(aa)
        bb = aa if panel else scaled(bb)
    region = pair["kind"] != "pixel"
    left_hull = right_hull = None
    if region:
        matrix = np.array(pair["matrix"], np.float64)
        right_hull = np.array(pair["hull"], np.int32)
        left_hull, _ = outlines(matrix, right_hull)
        left, right, mask = aligned(aa, bb, matrix, right_hull, pair["negative"])
    else:
        left, right = aa, bb
        mask = np.ones(aa.shape[:2], bool)
    # Agreement appears gray. Disagreement appears green or magenta.
    gray_a, gray_b = [cv.cvtColor(pixels, cv.COLOR_RGB2GRAY) for pixels in (left, right)]
    overlay = np.dstack((gray_b, gray_a, gray_b))
    overlay[~mask] //= 3
    labels = [
        "A · Aligned to B" if region else "A · Full figure",
        "B · Reference",
        "Overlay · Gray shows similar brightness",
    ]
    if panel:
        # A/B/C labels printed on a plate may refer to entirely different panels.
        labels[:2] = ["Gold region · Aligned to cyan", "Cyan region · Reference"]
    panels = "".join(
        f"<figure>{thumbnail(img, label)}<figcaption>{label}</figcaption></figure>"
        for img, label in zip((left, right, overlay), labels, strict=True)
    )
    if panel:
        layout = context(a, aa, "Both regions", left_hull, right_hull)
        coordinates = []
        for color, area in (("Gold", left_hull), ("Cyan", right_hull)):
            x, y, w, h = cv.boundingRect(area)
            coordinates.append(f"{color} at ({x}, {y}), {w} &times; {h}")
        return (
            f'<div class="triptych">{panels}</div>'
            "<details><summary>Inspect both locations in the original figure and caption</summary>"
            f"<p>{' · '.join(coordinates)}. Boxes in pixels from the top left of the "
            f"{aa.shape[1]} &times; {aa.shape[0]} working image.</p>"
            f'<div class="same-figure">{layout}</div></details>'
        )
    return (
        f'<div class="triptych">{panels}</div>'
        '<details><summary>Inspect original layout and captions</summary><div class="columns">'
        f"{context(a, aa, 'A', left_hull)}{context(b, bb, 'B', right_hull)}</div></details>"
    )


def pair_card(folder, index, pair, items, event, case, ai_note):
    status = event["decision"] if event else ("planted" if case else "unreviewed")
    label = "Same article" if pair["within_article"] else "Different articles"
    if pair["kind"] in KINDS:
        label = "Within one figure"
    kind = {
        "pixel": "Identical RGB pixels",
        "region": "Aligned region",
        "window": "Native-scale copy candidate",
        "panel": "Aligned panels",
        "panel-tile": "Matching panel interiors",
        "panel-wide": "Aligned rectangular panels",
    }[pair["kind"]]
    if case:
        label = "Control · " + case
    transform = [
        name
        for key, name in (("mirror", "mirrored"), ("negative", "contrast reversed"))
        if pair[key]
    ]
    if transform:
        kind += " · " + " and ".join(transform)
    metrics = ""
    if pair["kind"] != "pixel":
        support = (
            f"{pair['inliers']} distinct inliers"
            if pair["inliers"] is not None
            else "Translation only"
        )
        metrics = (
            f'<p class="small">{support} · Detail correlation {pair["correlation"]:.3f}'
            f" · Strongest shifted control {pair['shifted']:.3f}</p>"
        )
    note = f'<div class="note">{escape(event["note"])}</div>' if event else ""
    if ai_note:
        note += f'<div class="note"><strong>AI observation · Separate from human review</strong><br>{escape(ai_note["note"])}</div>'
    identity = escape(pair["id"])
    return f"""<article id="pair-{identity}">
        <div class="between"><div class="row"><h3>{index:02} &nbsp; {kind}</h3>
        <span class="tag neutral">{escape(label)}</span></div>
        <span class="tag warn">{escape(status)}</span></div>{metrics}
        {comparison(folder, pair, items)}{note}
        <p class="small">Pair ID &nbsp; <code>{identity}</code></p>
        </article>"""


def controls(folder):
    totals = read(folder / "controls.json")
    if totals.get("scope") == "panels":
        rows = "".join(
            f"<tr><td>{escape(name)}</td><td>{v['detected']} / {v['planted']}</td>"
            f"<td>{v['flagged_negatives']} / {v['negatives']}</td><td>{v['extras']}</td></tr>"
            for name, v in sorted(totals["cases"].items())
        )
        return f"""<div class="panel"><div class="between">
        <h3>{totals["detected"]} of {totals["planted"]} planted panel overlaps localized</h3>
        <strong>{totals["flagged_negatives"]} of {totals["negative_figures"]} distractor figures flagged</strong></div>
        <p>Only within-figure comparisons are scored. {totals["extra_regions"]} extra regions overall.
        Counts apply to these generated plates only. Missed regions remain in controls.json.</p>
        <details><summary>Recovery by condition</summary><table><thead><tr>
        <th>Condition</th><th>Recovered / planted</th><th>Flagged / negative</th><th>Extras</th></tr></thead>
        <tbody>{rows}</tbody></table></details></div>"""
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>{info['detected']} of {info['planted']}</td></tr>"
        for name, info in sorted(totals["cases"].items())
    )
    return f"""<div class="panel"><div class="between">
        <h3>{totals["detected"]} of {totals["planted"]} planted overlaps detected</h3>
        <strong>{totals["unexpected"]} extra matches in {totals["other_pairs"]:,} other pairs</strong></div>
        <p>Between-file controls on generated textures. Scores on these examples do not estimate sensitivity or precision on scientific figures.</p>
        <details><summary>By transformation</summary><table><thead><tr><th>Condition</th><th>Detected</th></tr></thead>
        <tbody>{rows}</tbody></table></details></div>"""


def corpus_details(manifest, result, items):
    missing = Counter(items[i].article for i in result.get("no_region_features", []))
    papers = list(manifest["articles"].values())
    excluded = sum(manifest["exclusions"].values())
    unavailable = sum(p["unavailable"] for p in papers)
    no_images = sum(p["status"] == "no_main_figures" for p in papers)
    other = sum(p["status"] == "excluded_metadata" for p in papers)
    rows = "".join(
        f"<tr><td>{escape(p['version'])}</td><td>{len(p['figures'])}</td>"
        f"<td>{len(p['figures']) - missing[p['version']]}</td></tr>"
        for p in papers
    )
    return f"""<details class="panel"><summary>Study selection and coverage by article</summary>
        <p>{manifest["hits"]} search hits · {excluded} excluded at selection · {other} excluded at metadata check ·
        {no_images} without eligible main figures · {unavailable} graphic references unavailable.</p>
        <p><code>{escape(manifest["config"]["query"])}</code></p>
        <table><thead><tr><th>PMC version</th><th>Figures</th><th>Local features</th></tr></thead>
        <tbody>{rows}</tbody></table></details>"""


def recovery_checks(folder: Path, manifest_sha256: str) -> str:
    """Summarize existing local experiments without pooling possibly overlapping samples."""
    rows = []
    for path in sorted(
        [*folder.glob("probe-*-*-*crop.json"), *folder.glob("panel-probe-*-*-*crop.json")]
    ):
        trial = read(path)
        if trial["manifest_sha256"] != manifest_sha256:
            continue
        modes = 3 if path.name.startswith("panel-probe-") else 2
        for mode, counts in sorted(trial["totals"].items()):
            found = sum(
                int(counts.get(k, 0))
                for k in ("pixel", "region", "window", "panel", "panel-tile", "panel-wide")
            )
            total = int(trial["per_case"])
            start = int(trial["offset"]) + 1
            date = escape(trial["measured_at"][:10])
            rows.append(
                f"<tr><td>{date}</td><td>{start} to {start + modes * total - 1}</td>"
                f"<td>{escape(mode)}</td><td>{found} / {total}</td></tr>"
            )
    if not rows:
        return ""
    return f"""<details class="panel"><summary>Recovery checks on known copies</summary>
        <p>Separate experiments on this snapshot, using JPEG copies and crops with known sources.
        Ranges refer to digest order. File probes alternate two transformations. Panel probes
        cycle through three transformations of local crops within generated figures.
        Results apply only to those transformations and settings at test time.</p>
        <table><thead><tr><th>Test date</th><th>Source range</th><th>Test</th><th>Found</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table></details>"""


def annual_coverage(folder: Path, manifest_sha256: str) -> str:
    path = folder / "coverage.json"
    if not path.exists():
        return ""
    verified = read(path)
    if verified["manifest_sha256"] != manifest_sha256 or verified["screen_sha256"] != digest(
        (folder / "screen.json").read_bytes()
    ):
        return ""
    fields = ("hits", "selected", "included", "files", "region_indexed", "panel_eligible")
    rows = []
    for year, row in [*sorted(verified["by_year"].items()), ("Total", verified["totals"])]:
        cells = "".join(f"<td>{int(row.get(k, 0)):,}</td>" for k in fields)
        rows.append(f"<tr><th>{escape(year)}</th>{cells}</tr>")
    return f"""<div class="panel"><div class="between"><h3>Coverage by first publication year</h3>
        <span class="tag">Offline replay verified · {escape(verified["verified_at"][:10])}</span></div>
        <div class="table-wrap"><table><thead><tr><th>Year</th><th>Hits</th><th>Selected</th>
        <th>With figures</th><th>Files</th><th>Region index</th><th>Panel search eligible</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table></div>
        <p>All years were searched together. Replay checks the cached article records, figure bytes and
        screen. Human interpretation remains separate. Panel eligibility does not guarantee recovery.</p></div>"""


def report(folder: Path) -> Path:
    result = current(folder)
    manifest = read(folder / "manifest.json")
    items = figures(manifest)
    coverage = result["coverage"]
    demo = manifest.get("synthetic", False)
    expected = read(folder / "expected.json") if demo else {}
    if manifest.get("panel_controls"):
        expected = {
            key: t["case"]
            for t in read(folder / "controls.json")["trials"]
            for key in t["recovered"]
        }
    events, ai_notes = {}, {}
    for entry in history(folder):
        dest = ai_notes if entry["decision"] == "ai-note" else events
        dest[entry["evidence"]] = entry
    stats = [
        (coverage["possible_pairs"], "Possible pairs")
        if demo
        else (coverage["articles_with_figures"], "Articles with figures"),
        (coverage["figures"], "Figure files"),
        (coverage["shortlisted"], "File pairs shortlisted"),
        (coverage["review_pairs"], "Pairs to inspect"),
    ]
    blocks = "".join(
        f'<div class="stat"><strong>{value:,}</strong>{label}</div>' for value, label in stats
    )

    def cards():
        if not result["pairs"]:
            yield '<div class="panel"><h3>No pairs reached the review threshold</h3><p>Small, smooth or heavily edited regions can escape detection. These results cannot rule out overlap.</p></div>'
        for i, p in enumerate(result["pairs"], 1):
            key = evidence(p)
            yield pair_card(
                folder, i, p, items, events.get(key), expected.get(p["id"]), ai_notes.get(key)
            )

    links = {}
    for pair in result["pairs"]:
        section = "Within figures" if pair["kind"] in KINDS else "Between files"
        links.setdefault(section, escape(pair["id"]))
    navigation = " · ".join(f'<a href="#pair-{key}">{label}</a>' for label, key in links.items())
    native_summary = ""
    if "native_indexed" in coverage:
        native_summary = f"{coverage['native_indexed']:,} entered the native-scale check. "
    if "native_compared" in coverage:
        native_summary += (
            f"Of the remaining file pairs, {coverage['native_compared']:,} fit the size constraints "
            f"and {coverage['native_refined']:,} reached full-resolution refinement. "
        )
    panel_summary = "<p>This screen compared distinct files only.</p>"
    panel_count = coverage.get("panel_matches", 0)
    if "panel_matches" in coverage:
        panel_summary = f"""<h3>Within each figure</h3>
        <p>{coverage["panel_eligible"]:,} of {coverage["figures"]:,} figures had enough keypoints or comparable components.
        {coverage["panel_feature_files"]:,} qualified for textured keypoints, {coverage.get("panel_wide_files", 0):,} for large rectangular panels and {coverage["panel_tile_files"]:,} for
        {coverage["panel_tile_pairs"]:,} component comparisons. The groups overlap.
        {coverage["panel_tile_limit"]:,} exceeded the component limit.
        {panel_count:,} candidates in {coverage["panel_files"]:,} figures passed the checks.
        A figure can contribute several candidates. Small, sparse or overlapping regions can be missed.</p>"""
    regions = (
        coverage["review_pairs"]
        - coverage["same_pixels"]
        - coverage.get("native_matches", 0)
        - panel_count
    )
    percent = 100 * coverage["region_indexed"] / coverage["figures"]
    extra = controls(folder) if demo else corpus_details(manifest, result, items)
    if not demo:
        extra = (
            annual_coverage(folder, result["manifest_sha256"])
            + extra
            + recovery_checks(folder, result["manifest_sha256"])
        )
    title = "Synthetic controls" if demo else "Figure overlap review"
    tag = "Generated examples" if demo else "Private review"
    css = files("oncofig").joinpath("report.css").read_text()
    markup = f"""<!doctype html>
    <html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
    <meta name="referrer" content="no-referrer"><title>{title} · {escape(folder.name)}</title>
    <style>{css}</style></head>
    <body><header><span class="brand"><span class="mark"></span>Oncology Figure Audit</span>
    <span class="tag">{tag}</span></header>
    <main><div class="hero"><div class="kicker">{escape(folder.name)} &nbsp; / &nbsp; {escape(result["screened_at"][:10])}</div>
    <h1>{title}</h1>
    <p class="lead">Review matching pixels in context. Shared controls, common layouts and credited reuse can all produce overlaps. A match does not establish an error or intent.</p></div>
    <div class="stats">{blocks}</div>{extra}
    <div class="panel"><div class="between"><h3>Local feature coverage</h3><strong>{coverage["region_indexed"]:,} of {coverage["figures"]:,} figures · {percent:.1f}%</strong></div>
    <div class="bar"><div style="width:{percent:.3f}%"></div></div>
    <p>{coverage["pixel_indexed"]:,} figures entered the identical-pixel check. {native_summary}Local features require texture.</p>
    {panel_summary}</div>
    <div class="between section"><h2>Pair review</h2><span class="small">{coverage["same_pixels"]} exact · {coverage.get("native_matches", 0)} native · {regions} regional · {panel_count} within figures</span></div>
    <nav>{navigation}</nav>"""
    footer = f"""<footer>Generated locally · {escape(result["screened_at"])} · Snapshot <code>{escape(result["manifest_sha256"][:12])}</code><br>
    {"All images are procedural controls." if demo else "Article data from Europe PMC and the U.S. National Library of Medicine, PubMed Central Article Datasets on AWS. This snapshot may be out of date. No endorsement is implied. Keep this report private."}
    </footer></main></body></html>"""

    def chunks():
        yield markup.encode()
        for card in cards():
            yield card.encode()
        yield footer.encode()

    path = folder / "report.html"
    write_chunks(path, chunks())
    return path
