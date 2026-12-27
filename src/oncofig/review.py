"""Private, auditable review notes. A reviewer can amend a decision without losing history."""

import json
from pathlib import Path

from .storage import digest, now, read, save

DECISIONS = ("ai-note", "artifact", "explained", "needs-context", "second-review", "reopen")


def current(folder: Path) -> dict:
    results = read(folder / "screen.json")
    if results["manifest_sha256"] != digest((folder / "manifest.json").read_bytes()):
        raise ValueError("The snapshot changed. Rerun screen before reviewing.")
    return results


def history(folder: Path) -> list:
    path = folder / "reviews.json"
    return read(path) if path.exists() else []


def evidence(pair: dict) -> str:
    fields = {k: v for k, v in pair.items() if k not in {"left", "right"}}
    return digest(json.dumps(fields, sort_keys=True).encode())


def record(folder: Path, identifier: str, decision: str, note: str) -> None:
    result = current(folder)
    if decision not in DECISIONS or not note.strip():
        raise ValueError("A valid decision and a non-empty reason are required.")
    pair = next((p for p in result["pairs"] if p["id"] == identifier), None)
    if pair is None:
        raise ValueError("Unknown pair ID for this run")
    events = history(folder)
    events.append(
        {
            "timestamp": now(),
            "pair": identifier,
            "evidence": evidence(pair),
            "decision": decision,
            "note": note.strip(),
            "screen_sha256": digest((folder / "screen.json").read_bytes()),
        }
    )
    save(folder / "reviews.json", events)
