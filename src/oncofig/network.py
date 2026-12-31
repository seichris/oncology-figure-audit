"""Single-stream public API client with a hard size bound and resumable local cache."""

import gzip
import hashlib
import time
import zlib
from pathlib import Path

import httpx

from .storage import digest, write

SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
MAX_BYTES = 16 * 1024 * 1024


def cache_bytes(data: bytes) -> bytes:
    """Keep small responses raw and losslessly compress large XML and JSON objects."""
    if len(data) < 8192:
        return data
    compressed = gzip.compress(data, compresslevel=6, mtime=0)
    return compressed if len(compressed) + 4096 < len(data) else data


def cached(path: Path) -> bytes:
    """Read both legacy and compressed responses under the same object bound."""
    with path.open("rb") as stream:
        magic = stream.read(2)
        stream.seek(0)
        if magic != b"\x1f\x8b":
            return stream.read(MAX_BYTES + 1)
        try:
            with gzip.GzipFile(fileobj=stream) as compressed:
                return compressed.read(MAX_BYTES + 1)
        except (gzip.BadGzipFile, EOFError, zlib.error):
            return b""


class Source:
    def __init__(self, client: httpx.Client | None, cache: Path):
        self.client = client
        self.cache = cache
        self.next_request = 0.0

    def get(self, url: str, checksum: str | None = None, *, cache: bool = True) -> bytes:
        if not url.startswith((BUCKET, SEARCH + "?")):
            raise ValueError("Unrecognized source")
        key = digest(url.encode())
        path = self.cache / key
        if cache and path.exists():
            data = cached(path)
            if len(data) <= MAX_BYTES and verified(data, checksum):
                return data
        if self.client is None:
            raise ValueError("Missing or corrupt archive object in offline verification")
        for attempt in range(4):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 0.4
            try:
                with self.client.stream("GET", url, follow_redirects=False) as response:
                    response.raise_for_status()
                    body = bytearray()
                    for chunk in response.iter_bytes(chunk_size=65536):
                        body.extend(chunk)
                        if len(body) > MAX_BYTES:
                            raise ValueError("Object exceeds size limit")
                data = bytes(body)
                if not verified(data, checksum):
                    raise ValueError("Empty object or PMC checksum mismatch")
                # Figure bytes are stored separately by content digest.
                if cache:
                    write(path, cache_bytes(data))
                return data
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                delay = 2 ** (attempt + 1)
                if isinstance(exc, httpx.HTTPStatusError):
                    if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                        raise
                    after = exc.response.headers.get("retry-after", "")
                    if after.isdecimal():
                        delay = max(delay, int(after))
                if attempt == 3 or delay > 120:
                    raise
                time.sleep(delay)
        raise AssertionError("unreachable")


def verified(data: bytes, checksum: str | None) -> bool:
    # MD5 is PMC's transfer checksum. Run manifests separately record SHA-256.
    return bool(data) and (
        checksum is None or hashlib.md5(data, usedforsecurity=False).hexdigest() == checksum
    )
