"""All inputs are invented locally. No network or journal figures are needed."""

import hashlib
from pathlib import Path

import httpx
import pytest
from defusedxml.common import DefusedXmlException

from oncofig.corpus import collect, latest, main_figures, object_ref, select
from oncofig.network import Source
from oncofig.storage import Figure, run_dir

VERSION = "PMC123.2"
JATS = b"""<article article-type="research-article" xmlns:xlink="http://www.w3.org/1999/xlink">
<front><article-meta><article-id pub-id-type="pmcid-ver">PMC123.2</article-id></article-meta></front>
<body>
<fig><label>Fig. 1</label><caption><p>First <b>example.</b></p></caption>
<graphic xlink:href="A.jpg"/></fig>
<supplementary-material><fig><graphic xlink:href="extra.jpg"/></fig></supplementary-material>
<fig id="B"><alternatives><graphic xlink:href="B.png"/></alternatives></fig>
</body></article>"""


def listing():
    return b"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
    <IsTruncated>false</IsTruncated>
    <Contents><Key>metadata/PMC123.1.json</Key></Contents>
    <Contents><Key>metadata/PMC123.2.json</Key></Contents>
    <Contents><Key>metadata/PMC1234.3.json</Key></Contents>
    </ListBucketResult>"""


def ref(name, data):
    return f"s3://pmc-oa-opendata/{VERSION}/{name}?md5={hashlib.md5(data, usedforsecurity=False).hexdigest()}"


def test_select_distinct_bounded_records():
    row = {
        "pmcid": "PMC12",
        "isOpenAccess": "Y",
        "pubType": "research-article",
        "doi": "10.X/A",
        "title": "My Paper.",
    }
    rows = [
        row,
        {**row, "pmcid": "PMC13", "doi": "10.x/a", "title": "Other"},
        {**row, "pmcid": "PMC14", "doi": "10.x/c", "title": "My paper"},
        {**row, "pmcid": "PMC15", "pubType": "letter"},
        {**row, "pmcid": "../../etc"},
    ]
    payload = {"hitCount": len(rows), "resultList": {"result": rows}}
    ids, skipped = select(payload, 5)
    assert ids == ["PMC12"]
    assert skipped == {"duplicate": 2, "other_publication_type": 1, "no_oa_identifier": 1}
    with pytest.raises(ValueError, match="oversized"):
        select(payload, 4)
    with pytest.raises(ValueError, match="Incomplete"):
        select({**payload, "hitCount": 6}, 20)


@pytest.mark.parametrize(
    "name", ["../secret.jpg", "file.jpg%2Fmore", "a/b.png", "https://example.org/a.jpg"]
)
def test_object_reference_cannot_leave_version(name):
    with pytest.raises(ValueError):
        object_ref(ref(name, b"data"), VERSION)


def test_main_figures_exclude_supplements_and_reject_entities():
    assert main_figures(JATS, VERSION) == [
        ("A.jpg", "Fig. 1", "First example."),
        ("B.png", "B", ""),
    ]
    with pytest.raises(ValueError, match="mismatch"):
        main_figures(JATS, "PMC999.1")
    with pytest.raises(DefusedXmlException):
        main_figures(b'<!DOCTYPE article [<!ENTITY x "no">]><article>&x;</article>', VERSION)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"license_code": "CC BY-NC"},
        {"is_retracted": True},
        {"is_pmc_openaccess": False},
        {"is_manuscript": True},
    ],
)
def test_version_and_rights_and_resume(tmp_path, change):
    requests = []

    def respond(request):
        requests.append(request.url.path)
        if request.url.path == "/":
            return httpx.Response(200, content=listing())
        if request.url.path == "/metadata/PMC123.2.json":
            return httpx.Response(
                200,
                json={
                    "pmcid": "PMC123",
                    "version": 2,
                    "license_code": "CC BY",
                    "is_retracted": False,
                    "is_pmc_openaccess": True,
                    "is_manuscript": False,
                    "xml_url": ref("PMC123.2.xml", JATS),
                    "media_urls": [ref("A.jpg", b"data"), ref("extra.jpg", b"none")],
                    **change,
                },
            )
        if request.url.path == "/PMC123.2/PMC123.2.xml":
            return httpx.Response(200, content=JATS)
        assert request.url.path == "/PMC123.2/A.jpg"
        return httpx.Response(200, content=b"data")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        src = Source(client, tmp_path / "cache")
        assert latest(src, "PMC123") == VERSION
        paper = collect(src, tmp_path, "PMC123")
        if change:
            assert paper["status"] == "excluded_metadata" and len(requests) == 2
        else:
            assert len(paper["figures"]) == 1 and paper["unavailable"] == 1
            assert Figure(**paper["figures"][0]).load(tmp_path) == b"data"
        assert collect(src, tmp_path, "PMC123") == paper
        assert len(requests) == (2 if change else 4)


def test_corrupt_content_never_cached(tmp_path):
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"changed"))
        ) as client,
        pytest.raises(ValueError, match="checksum"),
    ):
        Source(client, tmp_path).get("https://pmc-oa-opendata.s3.amazonaws.com/file.xml", "0" * 32)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["../escape", "A/B", "/tmp/x", ".", "", "a" * 64])
def test_run_name_is_local(name):
    with pytest.raises(ValueError):
        run_dir(name)
    assert run_dir("study-2024") == Path(".audit/study-2024")


def test_snapshot_repair_requires_frozen_contents(tmp_path, monkeypatch):
    from dataclasses import asdict

    from oncofig.corpus import restore_images
    from oncofig.network import BUCKET
    from oncofig.storage import digest

    f = Figure(VERSION, "A", "example", BUCKET + VERSION + "/A.jpg", digest(b"original"))
    snapshot = {"articles": {"PMC123": {"figures": [asdict(f)]}}}
    calls = []

    def fetch_image(self, url, *, cache):
        calls.append(url)
        assert not cache
        return b"original" if len(calls) == 1 else b"changed"

    monkeypatch.setattr(Source, "get", fetch_image)
    restore_images(tmp_path, snapshot)
    restore_images(tmp_path, snapshot)
    assert calls == [f.source]
    assert f.load(tmp_path) == b"original"
    f.path(tmp_path).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Remote file has changed"):
        restore_images(tmp_path, snapshot)
    assert f.path(tmp_path).read_bytes() == b"damaged"


def test_reject_cross_run_reuse_and_bad_config(tmp_path):
    from oncofig.corpus import fetch
    from oncofig.storage import save

    study = tmp_path / "study.toml"
    study.write_text("max_records=3")
    with pytest.raises(ValueError, match="query"):
        fetch(study, tmp_path)
    study.write_text('query="title"\nmax_records=1001')
    with pytest.raises(ValueError, match="max_records"):
        fetch(study, tmp_path)
    study.write_text('query="title"\nmax_records=10')
    save(tmp_path / "manifest.json", {"complete": True, "synthetic": True})
    with pytest.raises(ValueError, match="another snapshot"):
        fetch(study, tmp_path)
    assert not (tmp_path / "study.json").exists()


def test_no_redirect_or_foreign_origin(tmp_path):
    from oncofig.network import BUCKET

    def redirect(request):
        assert request.url.host == "pmc-oa-opendata.s3.amazonaws.com"
        return httpx.Response(302, headers={"Location": "https://example.net/"})

    with httpx.Client(transport=httpx.MockTransport(redirect), follow_redirects=True) as client:
        src = Source(client, tmp_path)
        with pytest.raises(httpx.HTTPStatusError):
            src.get(BUCKET + "version")
        with pytest.raises(ValueError, match="Unrecognized"):
            src.get("https://pmc-oa-opendata.s3.amazonaws.com.example.org/test.xml")
    assert not list(tmp_path.iterdir())


def test_offline_archive_and_screen_replay_with_annual_coverage(tmp_path, monkeypatch):
    from oncofig.controls import encode, texture
    from oncofig.corpus import search_url
    from oncofig.network import BUCKET
    from oncofig.report import annual_coverage
    from oncofig.screen import screen
    from oncofig.snapshot import replay_collection, verify_run
    from oncofig.storage import digest, read, save, write

    def forbid_network(*args, **kwargs):
        pytest.fail("Offline verification attempted to connect")

    monkeypatch.setattr(httpx.Client, "stream", forbid_network)
    data = encode(texture(203, 112))
    spec = {
        "started_at": "2020-04-04",
        "config": {"max_records": 20, "query": "FIRST_PDATE:[2020-01-01 TO 2025-12-31]"},
    }
    save(tmp_path / "study.json", spec)
    cache = tmp_path / "cache"
    search = cache / digest(search_url(spec["config"]).encode())
    save(
        search,
        {
            "hitCount": 2,
            "resultList": {
                "result": [
                    {
                        "pmcid": "PMC123",
                        "isOpenAccess": "Y",
                        "firstPublicationDate": "2020-01-01",
                        "pubType": "research-article",
                    },
                    {
                        "pmcid": "PMC124",
                        "isOpenAccess": "Y",
                        "firstPublicationDate": "2025-12-31",
                        "pubType": "letter",
                    },
                ]
            },
        },
    )
    write(cache / digest(f"{BUCKET}?list-type=2&prefix=metadata/PMC123.".encode()), listing())
    save(
        cache / digest(f"{BUCKET}metadata/{VERSION}.json".encode()),
        {
            "pmcid": "PMC123",
            "version": 2,
            "is_pmc_openaccess": True,
            "license_code": "CC BY",
            "is_retracted": False,
            "is_manuscript": False,
            "xml_url": ref(VERSION + ".xml", JATS),
            "media_urls": [ref("A.jpg", data)],
        },
    )
    xml_file = cache / digest(f"{BUCKET}{VERSION}/{VERSION}.xml".encode())
    write(xml_file, JATS)
    img_file = tmp_path / "images" / digest(data)
    write(img_file, data)
    write(tmp_path / "objects" / digest(f"{BUCKET}{VERSION}/A.jpg".encode()), digest(data).encode())
    paper = collect(Source(None, cache), tmp_path, "PMC123")
    manifest = {
        **spec,
        "complete": True,
        "search_sha256": digest(search.read_bytes()),
        "hits": 2,
        "exclusions": {"other_publication_type": 1},
        "articles": {"PMC123": paper},
    }
    save(tmp_path / "manifest.json", manifest)
    original = screen(tmp_path)
    verified = verify_run(tmp_path)
    assert verified["totals"]["files"] == 1 and verified["totals"]["unavailable"] == 1
    assert len(verified["by_year"]) == 6
    assert verified["by_year"]["2020"]["selected"] == 1
    assert verified["by_year"]["2025"]["excluded_search"] == 1
    assert read(tmp_path / "screen.json") == original
    assert "Offline replay verified" in annual_coverage(tmp_path, original["manifest_sha256"])
    assert not annual_coverage(tmp_path, "wrong")
    save(tmp_path / "screen.json", {**original, "pairs": [{}]})
    assert not annual_coverage(tmp_path, original["manifest_sha256"])
    with pytest.raises(ValueError, match="not be reproduced"):
        verify_run(tmp_path)
    write(img_file, b"changed")
    with pytest.raises(ValueError, match="offline verification"):
        replay_collection(tmp_path, manifest)
    assert img_file.read_bytes() == b"changed"
    write(img_file, data)
    write(xml_file, b"wrong XML")
    with pytest.raises(ValueError, match="offline verification"):
        replay_collection(tmp_path, manifest)
    write(xml_file, JATS)
    write(search, b"{}")
    with pytest.raises(ValueError, match="Search response"):
        replay_collection(tmp_path, manifest)


def test_six_year_study_keeps_pilot_filters():
    import tomllib

    studies = Path(__file__).parents[1] / "studies"
    pilot = tomllib.loads((studies / "bcr-2024.toml").read_text())
    expanded = tomllib.loads((studies / "bcr-2020-2025.toml").read_text())
    assert expanded["query"] == pilot["query"].replace(
        "2024-01-01 TO 2024-12-31", "2020-01-01 TO 2025-12-31"
    )
    assert expanded["max_records"] == 1000


def test_interrupted_stream_keeps_prior_result_and_no_partial_file(tmp_path):
    from oncofig.storage import write, write_chunks

    path = tmp_path / "report.html"
    write(path, b"older sheet")

    def blocks():
        yield b"partial"
        raise OSError("no space")

    with pytest.raises(OSError, match="no space"):
        write_chunks(path, blocks())
    assert path.read_bytes() == b"older sheet" and list(tmp_path.iterdir()) == [path]


def test_fetch_rechecks_prior_records_without_rewriting_prefix(tmp_path, monkeypatch):
    from oncofig import corpus
    from oncofig.storage import digest, read, save

    config = {"query": "fixture", "max_records": 50}
    spec = {"config": config, "started_at": "2020-03-01"}
    study = tmp_path / "query.toml"
    study.write_text('query="fixture"\nmax_records=50\n')
    save(tmp_path / "study.json", spec)
    records = [
        {"pmcid": f"PMC{i}", "isOpenAccess": "Y", "pubType": "research-article"}
        for i in range(101, 124)
    ]
    search = tmp_path / "cache" / digest(corpus.search_url(config).encode())
    save(search, {"hitCount": len(records), "resultList": {"result": records}})
    path = tmp_path / "manifest.json"
    frozen = {
        **spec,
        "complete": False,
        "search_sha256": digest(search.read_bytes()),
        "articles": {r["pmcid"]: {} for r in records[:17]},
        "errors": {},
    }
    save(path, frozen)
    saves = []
    calls = []

    def fake_collect(src, folder, identifier):
        calls.append(identifier)
        return {"status": "no_main_figures", "figures": []}

    def logged_save(file, manifest):
        saves.append((len(manifest["articles"]), manifest["complete"]))
        save(file, manifest)

    monkeypatch.setattr(corpus, "collect", fake_collect)
    monkeypatch.setattr(corpus, "save", logged_save)
    assert corpus.fetch(study, tmp_path)["complete"]
    assert calls == [r["pmcid"] for r in records]
    assert saves == [(20, False), (23, True)]
    save(path, frozen)
    altered = read(search)
    altered["metadata"] = "changed"
    save(search, altered)
    with pytest.raises(ValueError, match="Search changed"):
        corpus.fetch(study, tmp_path)
    assert read(path) == frozen


def test_cached_metadata_round_trips_and_limits_decompression(tmp_path, monkeypatch):
    import gzip

    from oncofig import network
    from oncofig.storage import digest, write

    url = network.BUCKET + "metadata/example.json"
    payload = b'{"caption":"' + b"synthetic " * 2200 + b'"}'
    path = tmp_path / digest(url.encode())
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=payload))
    ) as client:
        assert Source(client, tmp_path).get(url) == payload
    assert path.read_bytes().startswith(b"\x1f\x8b")
    assert Source(None, tmp_path).get(url) == payload
    write(path, payload)
    assert Source(None, tmp_path).get(url) == payload
    write(path, gzip.compress(payload)[:-5])
    with pytest.raises(ValueError, match="offline verification"):
        Source(None, tmp_path).get(url)
    monkeypatch.setattr(network, "MAX_BYTES", 1000)
    write(path, gzip.compress(payload))
    with pytest.raises(ValueError, match="offline verification"):
        Source(None, tmp_path).get(url)
    assert len(network.cached(path)) == 1001
