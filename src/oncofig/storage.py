"""Small, inspectable run directories. Never write into a path from an article."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes) -> None:
    write_chunks(path, (data,))


def write_chunks(path: Path, chunks: Iterable[bytes]) -> None:
    """Keep the previous output intact if generation or disk allocation fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            for block in chunks:
                tmp.write(block)
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save(path: Path, obj: object) -> None:
    write(path, (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def read(path: Path):
    return json.loads(path.read_bytes())


def run_dir(name: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", name):
        raise ValueError("Use a short lowercase run name with digits, dashes or underscores.")
    return Path(".audit") / name


@dataclass(frozen=True)
class Figure:
    article: str
    label: str
    caption: str
    source: str
    sha256: str

    def path(self, folder: Path) -> Path:
        if not re.fullmatch("[0-9a-f]{64}", self.sha256):
            raise ValueError("Invalid image digest")
        return folder / "images" / self.sha256

    def load(self, folder: Path) -> bytes:
        data = self.path(folder).read_bytes()
        if digest(data) != self.sha256:
            raise ValueError(f"Image changed for {self.article}, {self.label}")
        return data
