"""Discover a bounded cohort and collect only JATS-linked main figures from PMC."""

import json
import re
import sys
import tomllib
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlencode
from xml.etree.ElementTree import ParseError

import httpx
from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import fromstring

from .network import BUCKET, SEARCH, Source, verified
from .storage import Figure, digest, now, read, save, write

HREF = "{http://www.w3.org/1999/xlink}href"
IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:jpg|jpeg|png)", re.I)


def select(payload: dict, cap: int) -> tuple[list[str], Counter]:
    rows = payload["resultList"]["result"]
    if payload["hitCount"] != len(rows) or len(rows) > cap:
        raise ValueError(
            "Incomplete or oversized search. Narrow the study instead of truncating it."
        )
    if not rows:
        raise ValueError("Empty search. Check the query and its date range.")
    seen_ids, seen_dois, seen_titles = set(), set(), set()
    skipped = Counter()
    for row in sorted(rows, key=lambda r: r.get("pmcid") or ""):
        pmcid = row.get("pmcid") or ""
        doi = (row.get("doi") or "").strip().casefold()
        title = " ".join((row.get("title") or "").casefold().rstrip(".").split())
        if not re.fullmatch("PMC[1-9][0-9]+", pmcid) or row.get("isOpenAccess") != "Y":
            skipped["no_oa_identifier"] += 1
        elif "research-article" not in (row.get("pubType") or "").lower().split("; "):
            skipped["other_publication_type"] += 1
        elif pmcid in seen_ids or (doi and doi in seen_dois) or (title and title in seen_titles):
            skipped["duplicate"] += 1
        else:
            seen_ids.add(pmcid)
            seen_dois.add(doi)
            seen_titles.add(title)
    return sorted(seen_ids), skipped


def latest(source: Source, pmcid: str) -> str:
    listing = fromstring(source.get(f"{BUCKET}?list-type=2&prefix=metadata/{pmcid}."))
    if listing.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete PMC version listing")
    versions = []
    for key in listing.iterfind(".//{*}Key"):
        match = re.fullmatch(rf"metadata/{pmcid}\.([1-9]\d*)\.json", key.text or "")
        if match:
            versions.append(int(match[1]))
    if not versions:
        raise ValueError("No versioned PMC metadata")
    return f"{pmcid}.{max(versions)}"


def object_ref(ref: str, version: str) -> tuple[str, str]:
    # Only an exact version-bound basename is ever appended to the fixed HTTPS origin.
    match = re.fullmatch(
        rf"s3://pmc-oa-opendata/{re.escape(version)}/([A-Za-z0-9][A-Za-z0-9_.-]*)\?md5=([a-f0-9]{{32}})",
        ref,
    )
    if not match:
        raise ValueError("Unexpected PMC object reference")
    return match[1], match[2]


def main_figures(xml: bytes, version: str) -> list[tuple[str, str, str]]:
    root = fromstring(xml)
    article_id = root.findtext("./front/article-meta/article-id[@pub-id-type='pmcid-ver']")
    if article_id != version:
        raise ValueError("JATS identifier mismatch")
    if root.get("article-type") != "research-article":
        return []

    def walk(node):
        if node.tag in {"supplementary-material", "inline-supplementary-material", "sub-article"}:
            return
        if node.tag == "fig":
            yield node
        for child in node:
            yield from walk(child)

    result = []
    seen = set()
    for container in root.findall("body") + root.findall("floats-group"):
        for fig in walk(container):
            caption = fig.find("caption")
            text = " ".join("".join(caption.itertext()).split()) if caption is not None else ""
            label = fig.findtext("label") or fig.get("id") or "Unlabelled figure"
            for graphic in fig.findall("graphic") + fig.findall("alternatives/graphic"):
                name = graphic.get(HREF, "")
                if name and name not in seen:
                    seen.add(name)
                    result.append((name, label, text))
    return result


def collect(source: Source, folder: Path, pmcid: str) -> dict:
    version = latest(source, pmcid)
    raw = source.get(f"{BUCKET}metadata/{version}.json")
    meta = json.loads(raw)
    if meta["pmcid"] != pmcid or f"{pmcid}.{meta['version']}" != version:
        raise ValueError("PMC metadata mismatch")
    paper = {
        "version": version,
        "metadata_sha256": digest(raw),
        "license": meta.get("license_code"),
        "figures": [],
        "unavailable": 0,
    }
    if (
        meta.get("is_pmc_openaccess") is not True
        or meta.get("license_code") != "CC BY"
        or meta.get("is_retracted") is not False
        or meta.get("is_manuscript") is not False
    ):
        return {**paper, "status": "excluded_metadata"}
    name, checksum = object_ref(meta["xml_url"], version)
    if name != version + ".xml":
        raise ValueError("Unexpected XML object")
    xml = source.get(f"{BUCKET}{version}/{name}", checksum)
    paper["xml_sha256"] = digest(xml)
    media = {}
    for uri in meta.get("media_urls") or []:
        if IMAGE.fullmatch(uri.split("?")[0].split("/")[-1]):
            filename, md5 = object_ref(uri, version)
            media[filename] = md5
    for filename, label, caption in main_figures(xml, version):
        if filename not in media:
            paper["unavailable"] += 1
            continue
        url = f"{BUCKET}{version}/{filename}"
        md5 = media[filename]
        # An interrupted run can resume without fetching finished figures again.
        entry = folder / "objects" / digest(url.encode())
        if entry.exists():
            fig = Figure(version, label, caption, url, entry.read_text())
            path = fig.path(folder)
            if (
                path.is_file()
                and verified(data := path.read_bytes(), md5)
                and digest(data) == fig.sha256
            ):
                paper["figures"].append(asdict(fig))
                continue
        data = source.get(url, md5, cache=False)
        fig = Figure(version, label, caption, url, digest(data))
        write(fig.path(folder), data)
        write(entry, fig.sha256.encode())
        paper["figures"].append(asdict(fig))
    return {**paper, "status": "included" if paper["figures"] else "no_main_figures"}


def restore_images(folder: Path, snapshot: dict) -> None:
    """Repair missing files only if the remote content still matches the frozen digest."""
    with httpx.Client(headers={"User-Agent": "OncologyFigureAudit/0.1"}, timeout=30) as client:
        src = Source(client, folder / "cache")
        for paper in snapshot["articles"].values():
            for record in paper["figures"]:
                fig = Figure(**record)
                path = fig.path(folder)
                if path.is_file() and digest(path.read_bytes()) == fig.sha256:
                    continue
                if not fig.source.startswith(BUCKET):
                    raise ValueError("Unexpected image location")
                data = src.get(fig.source, cache=False)
                if digest(data) != fig.sha256:
                    raise ValueError("Remote file has changed. Start a fresh run.")
                write(path, data)


def search_url(config: dict) -> str:
    params = urlencode(
        {"query": config["query"], "format": "json", "pageSize": config["max_records"]}
    )
    return f"{SEARCH}?{params}"


def fetch(study: Path, folder: Path) -> dict:
    config = tomllib.loads(study.read_text())
    if not isinstance(config.get("query"), str) or not config["query"].strip():
        raise ValueError("A study needs a non-empty Europe PMC query")
    cap = config.get("max_records")
    if type(cap) is not int or not 1 <= cap <= 1000:
        raise ValueError("max_records must be between 1 and 1000")
    spec = folder / "study.json"
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and not spec.exists():
        raise ValueError("Run already belongs to another snapshot. Pick a fresh run name.")
    if spec.exists():
        if read(spec)["config"] != config:
            raise ValueError("Run already belongs to a different study. Pick a fresh run name.")
    else:
        save(spec, {"started_at": now(), "config": config})
    snapshot = read(manifest_path) if manifest_path.exists() else None
    if snapshot and snapshot["complete"]:
        restore_images(folder, snapshot)
        return snapshot
    with httpx.Client(headers={"User-Agent": "OncologyFigureAudit/0.1"}, timeout=30) as client:
        src = Source(client, folder / "cache")
        raw = src.get(search_url(config))
        payload = json.loads(raw)
        selected, exclusions = select(payload, cap)
        if not selected:
            raise ValueError("No eligible records")
        manifest = {
            **read(spec),
            "search_sha256": digest(raw),
            "hits": payload["hitCount"],
            "exclusions": dict(exclusions),
            "articles": {},
            "errors": {},
            "complete": False,
        }
        if snapshot and snapshot["search_sha256"] != manifest["search_sha256"]:
            raise ValueError("Search changed during collection. Pick a fresh run name.")
        # Each object is cached as it arrives. Recheck that cache on resume but
        # avoid rewriting the entire manifest for every already-verified paper.
        completed = len(snapshot["articles"]) if snapshot else 0
        for i, pmcid in enumerate(selected, 1):
            try:
                paper = collect(src, folder, pmcid)
                manifest["articles"][pmcid] = paper
                progress = f"{paper['status']} ({len(paper['figures'])} images)"
            except (httpx.HTTPError, ValueError, KeyError, ParseError, DefusedXmlException) as exc:
                progress = f"{type(exc).__name__}: {exc}"
                manifest["errors"][pmcid] = progress
            print(f"{i}/{len(selected)} {pmcid} {progress}", file=sys.stderr, flush=True)
            if (i == 1 and not snapshot) or (i > completed and i % 10 == 0):
                save(manifest_path, manifest)
    manifest.update(complete=not manifest["errors"], finished_at=now())
    save(manifest_path, manifest)
    return manifest
