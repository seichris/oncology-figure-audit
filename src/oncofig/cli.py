"""The network is used only by the explicit fetch command."""

import argparse
import sys
from pathlib import Path

import httpx

from .corpus import fetch
from .storage import run_dir


def main() -> int:
    parser = argparse.ArgumentParser(prog="oncofig", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "fetch", help="Snapshot a bounded Europe PMC study and its main figures"
    )
    collect.add_argument("study", type=Path)
    collect.add_argument("--run", required=True, help="Local snapshot name, e.g. bcr-2024")
    args = parser.parse_args()
    try:
        folder = run_dir(args.run)
        if args.command == "fetch":
            manifest = fetch(args.study, folder)
            n = sum(len(a["figures"]) for a in manifest["articles"].values())
            print(
                f"{manifest['hits']} search hits · {n} figures · {len(manifest['errors'])} errors"
            )
            print(folder / "manifest.json")
            if not manifest["complete"]:
                print(
                    "Incomplete snapshot. Inspect local errors and rerun fetch to resume.",
                    file=sys.stderr,
                )
                return 1
    except (ValueError, OSError, httpx.HTTPError) as exc:
        print(f"oncofig: {exc}", file=sys.stderr)
        return 2
    return 0
