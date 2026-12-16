# Agent Note: Paper draft built from result files

Status: implemented

## Problem

The paper reports about 120 numbers and 13 tables from nine experiment records. Typed by hand,
they go stale when a scorer is rerun or a record gets an addendum, and nobody can tell which file
a number came from. The Llama H100 results (about 75 MB, 270 files) live only on the results
branch `origin/results/h100-20261128`, not on the working branch.

## Decision

`paper/draft.src.md` holds the prose. Each number is a `{{v:key}}` directive that names a key in
`paper/values.yaml` (source file, dot path, format). Each table is a `{{md:source#heading}}`
directive that copies the first Markdown table after a heading line of a generated report
(`score.md`, `ANALYSIS.md`, `TABLES.md`). `scripts/build_paper.py` writes `paper/draft.md`;
`--check` fails if the draft is stale. A directive that does not resolve stops the build.

A source is a repo-relative path or `<40-hex sha>:<path>`, read with `git show`. The H100 tables
come from `ed01fb09...` (the same commit `scripts/score_llama_honesty_cost.py` pins), so the
results branch stays the archive and nothing is copied. A branch name or short sha is refused,
because a branch can move under the draft.

## Alternatives considered

- **Numbers typed into the draft.** Rejected: the outline (2026-11-12) already went stale
  (three seeds, empty result slots) before any result existed.
- **Copy the H100 results into the working branch.** Rejected: 75 MB of per-run files to serve
  13 numbers' worth of tables; the results branches exist to keep that out of the code branch.
- **Read sources by branch name.** Rejected: a force-push or a later commit on the branch would
  change the paper silently.
- **Generate the whole paper from Python.** Rejected: prose edits would need code edits, and the
  adviser cannot edit it.

## Consequences

- Rerunning a scorer and then `scripts/build_paper.py` updates every number and table that
  depends on it. `--check` shows when the draft lags the results.
- Numbers that no result file holds (for example, a ratio of two reported values) cannot appear
  as numbers in the draft; the text states them qualitatively or the scorer must write them.
- The H100 values table has no JSON summary, so the draft cites those values through the
  `ANALYSIS.md` tables, not inline.
- Tests: `tests/test_build_paper.py` (values, tables, pinned-commit sources, heading-only match,
  unresolved directives).
