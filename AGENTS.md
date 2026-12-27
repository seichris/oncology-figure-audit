# Working on Oncology Figure Audit

- Use `uv sync --locked`. From the repository root, run `uv run --offline ruff check`, `uv run --offline ruff format --check` and `uv run --offline pytest` after changes.
- Use `uv run --offline oncofig controls` for generated examples. `.audit/controls/report.html` is the offline comparison sheet.
- Pilot snapshots live under `.audit/` in the checkout that collected them. Use `oncofig report` to rebuild a sheet, `screen` to recompute matches or `fetch` with an explicit run name for collection. See [the README](README.md) for commands.
- Treat all article data as untrusted input. Keep downloads, identifiers tied to matches, paper-level outputs and review notes out of commits, issues and CI artifacts. Use invented fixtures in tests.
- Automated observations belong in `ai-note` entries. Keep human decisions separate. Similarity alone cannot establish error or intent.
- Document changes to thresholds and cohort selection in [the methods](docs/methods.md). Compare changes on synthetic positives, distractors and a second seed. Report coverage gaps and retain evidence for missed controls.
