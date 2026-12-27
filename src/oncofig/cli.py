"""Screen published figures locally. Only fetch makes network requests."""

import argparse
import sys
from pathlib import Path

import httpx

from .controls import calibrate, evaluate
from .corpus import fetch
from .probe import probe
from .report import report
from .review import DECISIONS, record
from .screen import screen
from .storage import read, run_dir


def arguments():
    parser = argparse.ArgumentParser(prog="oncofig", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "fetch", help="Snapshot a bounded Europe PMC study and its main figures"
    )
    collect.add_argument("study", type=Path)
    collect.add_argument("--run", required=True, help="Local snapshot name, e.g. bcr-2024")
    controls = commands.add_parser("controls", help="Generate, screen and score synthetic examples")
    controls.add_argument("--run", default="controls")
    controls.add_argument("--seed", type=int, default=2024)
    controls.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    scan = commands.add_parser("screen", help="Compare figures in a completed local snapshot")
    scan.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    render = commands.add_parser("report", help="Regenerate the offline review sheet")
    review = commands.add_parser(
        "review", help="Record a private review decision and refresh the sheet"
    )
    review.add_argument("pair", help="Pair ID from the local review sheet")
    review.add_argument("decision", choices=DECISIONS)
    review.add_argument("--note", help="Explanation. If omitted, read a line from stdin.")
    check = commands.add_parser(
        "probe", help="Measure recovery on known transformations of local figures"
    )
    check.add_argument(
        "--per-case",
        type=int,
        default=32,
        help="Distinct source figures per transformation (default 32)",
    )
    check.add_argument(
        "--offset", type=int, default=0, help="Skip this many distinct files in digest order"
    )
    check.add_argument(
        "--offset-crop", action="store_true", help="Choose reproducible off-center crop locations"
    )
    for command in (scan, render, review, check):
        command.add_argument("--run", required=True)
    return parser.parse_args()


def main() -> int:
    args = arguments()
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
            return 0
        if args.command == "probe":
            measurement = probe(folder, args.per_case, args.offset, random_crop=args.offset_crop)
            for mode, counts in measurement["totals"].items():
                found = sum(counts.get(k, 0) for k in ("region", "pixel", "window"))
                print(f"{mode}: {found}/{args.per_case} known pairs recovered")
            print(folder / f"probe-{args.offset}-{args.per_case}-{measurement['crop']}.json")
            return 0
        if args.command == "controls":
            score = calibrate(folder, args.seed, args.repeats)
            print(
                f"{score['detected']}/{score['planted']} planted overlaps detected · "
                f"{score['unexpected']} extra matches in {score['other_pairs']:,} other pairs"
            )
        elif args.command == "screen":
            results = screen(folder, workers=args.workers)
            if read(folder / "manifest.json").get("synthetic"):
                evaluate(folder, results)
            c = results["coverage"]
            print(
                f"{c['figures']} figures · {c['region_indexed']} in region index · "
                f"{c['review_pairs']} pairs for review"
            )
        elif args.command == "review":
            note = input("Private rationale: ") if args.note is None else args.note
            record(folder, args.pair, args.decision, note)
        print(report(folder).resolve())
    except (ValueError, OSError, EOFError, httpx.HTTPError) as exc:
        print(f"oncofig: {exc}", file=sys.stderr)
        return 2
    return 0
