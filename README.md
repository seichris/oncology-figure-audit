# Oncology Figure Audit

[![Tests](https://github.com/seichris/oncology-figure-audit/actions/workflows/test.yml/badge.svg)](https://github.com/seichris/oncology-figure-audit/actions/workflows/test.yml)

Find matching regions in published figures and inspect them side by side. This Python tool compares images on a CPU, checks the alignment against deliberately shifted copies and builds an offline HTML review sheet. It needs no GPU, API key or model subscription.

**A match is a reason to look more closely.** Shared illustrations, standard chart labels, credited reuse and common controls can all match. Visual similarity alone cannot establish error or intent.

![Two generated textures with a mirrored patch outlined in yellow and the aligned detail shown in gray](docs/synthetic-example.jpg)

*Generated example. The outline follows a patch reflected into the second image. The overlay compares the aligned regions.*

## Try it with known answers

From a checkout with [uv](https://docs.astral.sh/uv/) installed, run

~~~sh
uv sync --locked
uv run --offline oncofig controls
~~~

Open `.audit/controls/report.html`. The generated examples include whole-image copies, JPEG recompression, a rotated and resized crop, mirrors, contrast reversal and small patches. Each pair shows both images, a registered overlay and expandable source layouts. Gray indicates similar **luminance**. Green and magenta reveal differences. A highlighted region can include unrelated pixels.

To test two regions in the **same figure**, run

~~~sh
uv run --offline oncofig controls --panels
uv run --offline oncofig controls --panels --run panel-validation --seed 834701 --repeats 6
~~~

The first sheet is `.audit/panel-controls/report.html`. Expand the original layout to see both locations together, outlined in gold and cyan. The coordinates refer to the working image, independently of any printed panel letters. The score checks where the regions landed and how they align. Distractors include shared axes with different values, common legends, similar bands and centred round objects. Each trial, including missed regions, stays in `controls.json`.

The [harder examples](docs/methods.md#harder-examples-and-misses) show how resizing, small patches and partial obstruction can defeat the search. Run `uv run --offline python scripts/check_panel_limits.py` to reproduce them.

## Run the first study

[The pilot query](studies/bcr-2024.toml) selects open-access research articles in *Breast Cancer Research* first published in 2024 with “breast cancer” in the title. No selection by author or citation count. The query covers a slice of a single journal and cannot represent oncology as a whole.

Use the following commands in a new checkout. If you already have a pilot you want to preserve, choose a fresh name for both commands. Running `screen` again replaces that run's detector output.

~~~sh
uv run oncofig fetch studies/bcr-2024.toml --run bcr-2024
uv run --offline oncofig screen --run bcr-2024
~~~

Open `.audit/bcr-2024/report.html`. The summary distinguishes articles with figures, files with enough detail for a region search, candidate pairs and pairs retained for inspection. Check both complete figures and captions before interpreting any crop. The search compares separate files, including files in the same paper. A second pass catches native-scale copies even when a chart has few distinctive points. The within-figure search examines separate regions of every file. An older sheet generated before this search was added covers separate files only. Rebuilding a report does not recompute the screen.

- `fetch` uses the [Europe PMC REST API](https://europepmc.org/RestfulWebService) and the [NLM cloud service](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/). Rerun it with the same name to resume interrupted collection or restore missing images against frozen digests. A fresh name requests a new snapshot.
- `screen` works from the local snapshot. An incomplete collection stops the scan. Use `--workers 1` to reduce peak memory during feature extraction.
- `report` rebuilds the sheet from saved results. Run `uv run --offline oncofig report --run bcr-2024` to include the latest notes.

## Extend the study across six years

[The expanded study](studies/bcr-2020-2025.toml) retains the pilot filters and covers 1 January 2020 through 31 December 2025, inclusive. Use a separate run name so the 2024 pilot, screen and review history stay intact. All six years enter the same search for overlaps, including comparisons between years.

~~~sh
uv run --offline oncofig fetch studies/bcr-2020-2025.toml --run bcr-2020-2025
uv run --offline oncofig screen --run bcr-2020-2025 --no-report
uv run --offline oncofig verify --run bcr-2020-2025
~~~

`fetch` connects to the two archives even when uv is offline. The other steps use local data. The six-year study needs more disk, memory and CPU time than the pilot. `--no-report` defers rendering until verification. `verify` replays the cached search, selection, version and rights checks, XML and figure transfers, then independently reruns the screen. It leaves the stored evidence and decisions in place. On agreement it writes `coverage.json` and an offline sheet with annual counts. A changed snapshot or detector can fail replay. Verification establishes reproducibility. Interpreting a match requires human review.

## Measure what the screen can miss

Test the detector on known transformations of the local image mix. These commands use separate groups of 64 files from the same snapshot. The second group uses varied crop positions.

~~~sh
uv run --offline oncofig probe --run bcr-2024
uv run --offline oncofig probe --run bcr-2024 --offset 64 --offset-crop
uv run --offline oncofig report --run bcr-2024
~~~

Each run tests 32 re-encoded copies and 32 cropped copies with the entire original collection present. The test copies stay in memory and never enter the review queue. Expand **Recovery checks on known copies** in the rebuilt sheet to see which transformations were recovered. They cannot establish how common problematic reuse is.

For within-figure recovery, use `probe --panels` on a separate run. Each repetition uses three distinct sources. The examples below use non-overlapping digest ranges. The generated images stay in memory and only the measurements and reconstruction details are saved.

~~~sh
uv run --offline oncofig probe --run bcr-2020-2025 --panels
uv run --offline oncofig probe --run bcr-2020-2025 --panels --offset 96 --offset-crop
uv run --offline oncofig report --run bcr-2020-2025
~~~

## Review privately

Copy a pair ID from the sheet and replace `PAIR_ID` below. The command prompts for your reason so it need not appear in shell history.

~~~sh
uv run --offline oncofig review --run bcr-2024 PAIR_ID needs-context
~~~

Use `artifact` for a detector error, `explained` for understood overlap, `needs-context` for uncertainty, `second-review` for an independent read or `reopen` to revisit a decision. An `ai-note` adds an observation without changing the human review state. Prior entries remain in `reviews.json`. Only notes on unchanged evidence appear on a regenerated sheet.

**Keep `.audit/` private.** It contains third-party images, local records and unverified comparisons. The report embeds the images. Sharing the HTML shares the evidence. Please use synthetic examples in public issues. This tool sends no reports or correspondence.

## How it works

The [methods and limitations](docs/methods.md) cover selection, matching thresholds, calibration, review and next steps. This independent implementation draws on [Casey Handmer’s playbook](https://science.caseyhandmer.com/playbook/) and [figure-screen](https://github.com/CHandmer/figure-screen).

In Codex, the [local environment](.codex/environments/environment.toml) provides actions to run synthetic controls, check the code or rebuild an existing pilot report. New worktrees install the locked dependencies. They do not download papers or copy private data.

~~~sh
uv run --offline ruff check
uv run --offline ruff format --check
uv run --offline pytest
~~~

## Sources

Europe PMC supplies discovery metadata. The U.S. National Library of Medicine supplies full text and images through the [NIH NLM NCBI PubMed Central Article Datasets on AWS](https://registry.opendata.aws/ncbi-pmc/). The first pilot accessed the datasets on 27 December 2026. See the [dataset terms](https://pmc-oa-opendata.s3.amazonaws.com/README.txt). No endorsement is implied. Local snapshots may become outdated. Check article and figure credits before any reuse.

## License

The code and documentation are available under the [MIT License](LICENSE). Articles and figures collected with this tool keep their own licenses and are not included here.
