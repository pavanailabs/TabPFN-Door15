# Which Rust crates will go quiet? TabPFN-Rel on the crates.io database

Entry for door 15 of the Advent of TabPFN-4, the TabPFN-Rel Challenge. Track 1, "Apply it".

crates.io publishes a daily dump of its production database: every crate, every
release, who published it, and which crates each release depends on. This repo
points [TabPFN-Rel](https://github.com/PriorLabs/tabpfn-rel) at those tables and
asks three questions about the year ahead.

| Task | Question | Crates scored |
|---|---|---:|
| `lapse` | Will a crate that others depend on go a year without a release? | 37,058 |
| `adoption` | Will a crate published in the past year be picked up by another maintainer? | 47,469 |
| `growth` | How many new outside dependents will an established crate gain in a year? | 5,009 |

The models see the database as it stood on 15 December 2025 and are scored on
what happened in the 365 days after. The answer for a crate is spread over other
crates' rows: whether the crates that depend on it are still releasing, what its
maintainers publish elsewhere, how the crates it builds on are doing. That is
what makes it awkward to put in one row per crate by hand.

## Findings

1. **A schema with a loop hides the dependency graph, and a second YAML file
   fixes it.** In the plain schema `deps` points to `crates` twice. TabPFN-Rel's
   feature synthesis does not pass through the entity table a second time, so it
   counts a crate's dependencies and dependents but sees nothing of the crates
   at the other end.
   Listing the same Parquet files again under other names turns the loop into
   branches (334 feature columns become 510). No data is added and no feature is
   written by hand. It improved TabPFN-Rel on all three tasks: lapse +0.0034
   AUROC [+0.0026, +0.0042], adoption +0.0076 [+0.0054, +0.0098], growth MAE
   -8.2 [-11.4, -5.6]. The gain is not an artefact of four arbitrary id columns
   that only the plain schema produces: with those removed the lead is the
   same.
2. **TabPFN-Rel from two YAML files matched 257 lines of hand-written SQL with a
   tuned LightGBM** on the 2026 test year: ahead on lapse (0.8424 against
   0.8352), level on adoption (0.8715 against 0.8730) and on growth (MAE 182
   against 187, interval includes zero). It was far ahead of GraphSAGE on all
   three.
3. **The hand-built columns given to TabPFN-4 were the best model on every
   task** (lapse 0.8477, adoption 0.8819, growth MAE 177). TabPFN-Rel's
   synthesis aggregates whole histories: it has no "in the last 90 days" and
   nothing computed between consecutive rows, such as a crate's usual gap
   between releases. Adding its columns to the hand-built ones changed nothing
   on lapse.
4. **A year earlier the ranking is less kind to TabPFN-Rel.** With every date
   moved back one year, it trails hand-built SQL + LightGBM on lapse by 0.013
   AUROC, is level on adoption and ahead on growth.
5. **`crate_owners` cannot be replayed.** The dump keeps only today's owners. At
   a past date, crates with no visible owner lapse at 13.5% against 41.7% for
   the rest: the gap is information from the future. The table is left out.
6. **A forecast with no answer yet.** Fitted on every labelled year, TabPFN-Rel
   scores the 146,045 crates active at the dump date. `results/forecast.csv`
   can be checked against a dump taken in December 2027.

All numbers are in [`results/report.md`](results/report.md), with paired
bootstrap intervals.

![Scores](results/scores.png)

## Data

The dump is at `https://static.crates.io/db-dump.tar.gz` (2.7 GB, rebuilt every
24 hours). `make data` downloads it and records its timestamp and checksum in
`data/source.json`. Results here use the dump of 2026-12-23. The dump is not
redistributed in this repo.

`src/prepare.py` turns the raw CSVs into nine Parquet tables. It makes three
kinds of change and nothing else:

- Columns that change after a row is written are dropped: `downloads`,
  `yanked` and `updated_at` on releases, and the crate-level `description`,
  `readme`, `homepage`, `repository`, `documentation`, `updated_at` and upload
  limits (they hold the latest values). Free text and checksums on releases are
  dropped too. `users` keeps ids only. `crate_owners` and `teams` are not given
  to the models (finding 5), and the dump's undated keyword and category links
  are replaced by dated ones.
- Rows without a date get the date of the release they belong to. `deps` is one
  row per pair of crates, dated at the first release that declared the
  dependency. Keyword and category links come from each release's own list and
  are dated at the first release that carried them.
- Structured cells are parsed into numbers: the version string into major,
  minor and patch, feature and binary lists into counts, line counts from JSON.

| Table | Rows | What it holds |
|---|---:|---|
| `crates` | 420,634 | id, name, creation date |
| `versions` | 4,179,172 | one row per release: publisher, version numbers, licence, edition, size, line counts |
| `deps` | 3,632,992 | dependent crate, dependency crate, date, kind, optional, same maintainer |
| `users` | 156,342 | ids |
| `keywords`, `categories` | 66,991 and 104 | names |
| `crate_keywords`, `crate_categories` | 1,036,364 and 423,007 | dated links |

`results/profile.md` has the yearly label rates and the owners check.

## Two schema files

```
tasks/database.yaml                     tasks/database_unrolled.yaml

users <- versions -> crates             users <- versions -> crates
         deps -> crates (both keys)     crates <- deps  -> upstream   <- upstream_versions
                                        crates <- rdeps -> downstream <- downstream_versions
keywords <- crate_keywords -> crates    keywords and categories as on the left
categories <- crate_categories -> crates
```

`upstream`, `downstream` and their version tables are the same files as
`crates` and `versions`, listed under a second name. `rdeps` is `deps` with its
two foreign keys swapped. With them TabPFN-Rel builds columns such as "average
time since the last release among the crates that depend on me", which was the
third most useful column for LightGBM on lapse. On each task at least 11% of
LightGBM's gain comes from columns that pass through the mirror tables.

One check on that comparison. In the plain schema synthesis also emits the most
common value of each `deps` key per crate. Every pair of crates occurs once, so
that is an arbitrary neighbour's id, and it changes from one build to the next.
The unrolled schema has no such columns. Removing them from the plain matrix
moved nothing (lapse -0.0003, adoption -0.0007, growth MAE -0.6, all intervals
include zero), and the unrolled schema's lead over that matrix is +0.0037,
+0.0083 and MAE -7.7.

Each task is one more YAML file with the label query (`tasks/lapse.yaml`, 31
lines). The cuts are a year apart: train on cuts up to December 2023, validate
on 2024-12-14, test on 2025-12-15.

## What is compared

| Run | Features | Model |
|---|---|---|
| floors | none, the crate's earlier labels, one column | constant, mean, rank |
| GraphSAGE | the graph | RelArena's `graphsage` at its defaults |
| hand + LightGBM | 107 columns from `src/hand_features.sql` | LightGBM, small grid chosen on validation |
| DFS + LightGBM | TabPFN-Rel's own matrix, saved to disk | same grid |
| TabPFN-Rel | `TabPFNRel(model="client")` as shipped, either schema | TabPFN-4 through the API |
| hand + TabPFN-4 | the hand-built columns | TabPFN-4 with TabPFN-Rel's backend settings |

The hand-built table covers release counts over 30, 90, 180 and 365 days, gaps
between releases, the latest release's attributes, dependents and dependencies
by window, how recently the dependencies released, the maintainers' other
crates, and keyword and category popularity. Both feature sets get the crate's
earlier labels, as TabPFN-Rel does by default.

## Results

Test year 2026. AUROC for lapse and adoption, mean absolute error for growth.

| Features | Model | lapse | adoption | growth MAE |
|---|---|---:|---:|---:|
| one column | rank | 0.754 | 0.738 | 201.4 |
| the graph | GraphSAGE | 0.797 | 0.812 | 244.2 |
| TabPFN-Rel's, plain schema | LightGBM | 0.827 | 0.846 | 196.5 |
| TabPFN-Rel's, unrolled schema | LightGBM | 0.835 | 0.851 | 194.0 |
| hand-built SQL | LightGBM | 0.835 | 0.873 | 187.4 |
| TabPFN-Rel's, plain schema | TabPFN-Rel | 0.839 | 0.864 | 190.4 |
| TabPFN-Rel's, unrolled schema | TabPFN-Rel | 0.842 | 0.872 | 182.1 |
| hand-built SQL | TabPFN-4 | 0.848 | 0.882 | 177.0 |

On the same columns TabPFN-4 beat the tuned LightGBM in all six pairs: by
0.008 to 0.021 AUROC and by 10 to 12 MAE. Three seeds of TabPFN-Rel on each
schema span at most 0.003 AUROC, and the unrolled schema stays ahead with the
seeds averaged (lapse +0.0034 [+0.0028, +0.0041], adoption +0.0075 [+0.0054,
+0.0096]).

TabPFN-Rel's lapse probabilities are calibrated: of the 2,041 crates given more
than 0.9, 94% published nothing; of the 8,558 given less than 0.1, 4.6%.

### Where TabPFN-Rel did not help

- **Recent windows and gaps.** The most useful hand-built columns on lapse are
  days since the last release, months with a release in the past year, and how
  overdue the next release is against the crate's own rhythm. Synthesis gets
  the first and has no way to write the other two. On lapse, TabPFN-4 on the crate's own
  releases alone scores 0.831, the plain schema 0.839, the unrolled schema
  0.842, the hand-built columns 0.848. Adding 16 hand-built window counts to the
  unrolled matrix gives 0.844. Adding every hand-built column gives 0.848, the
  same as the hand-built columns alone, and on growth the union is worse than
  the hand-built columns alone (MAE 180 against 177).
- **A year earlier** (cut 2024-12-14, scored on 2025): lapse 0.794 for
  TabPFN-Rel against 0.807 for hand-built SQL + LightGBM and 0.809 for
  hand-built SQL + TabPFN-4. On the synthesised columns LightGBM was slightly
  ahead of TabPFN-4 there (0.0024). The unrolled schema's gain on lapse was
  +0.0008 with an interval that includes zero; on adoption it held (+0.0064).
  On growth TabPFN-Rel was ahead of the LightGBM baseline (MAE 26.2 against
  31.6).
- **GraphSAGE** needed two workarounds to run on these tables (`src/gnn.py`):
  relbench reads every time column as nanoseconds, which switched off the
  cut on future neighbours until the columns were cast, and it guesses column
  types from an unseeded sample, so the fit and predict graphs could disagree.
  It was run at RelArena's defaults with no tuning. On growth it is worse than
  repeating last year's count, because RelArena clips regression output to the
  range of the training target and 2026 went far beyond it.

### Things to keep in mind

- 2026 is unusual: half of all crates and releases in the dump were published
  that year, and the mean growth label is 266 against 81 the year before.
- "No release for a year" is not "abandoned". Many small crates are finished.
- Crates deleted from the registry are missing from the dump, also at past
  dates.
- `deps.same_maintainer` is true when one user had published both crates by the
  date of the dependency, or when the two crates share an owner who is still an
  owner today. The second part uses the owners table and is an approximation.
- 551,716 older releases have no recorded publisher.
- Rebuilding the features from the same dump gives the same matrices except
  for the mode columns, where ties are broken differently (the has_lib mode in
  under 0.2% of rows, the plain schema's key modes in 40 to 50%). In a clean
  clone the three LightGBM runs on lapse came out at 0.8352 (hand-built,
  identical), 0.8262 (plain, 0.8274 here) and 0.8344 (unrolled, 0.8345 here).
- Numbers move a little with the dump date. Cuts are fixed dates, so a later
  dump differs only by deleted crates and edited rows.

## Forecast and lookup

`src/forecast.py` moves the test cut to the dump date. RelArena refuses a test
cut with no labels after it, so the script builds that table itself; the fit is
`TabPFNRel(model="client")` as before. Of 146,045 crates with a release in the
past year and at least one dependent, it expects 61,399 to publish nothing
before 23 December 2027; 86 of those with a probability over 0.5 have 100 or
more dependents.

`src/lookup.py` reads a crate's newest release at the test date and lists what
the model said about each of its dependencies, next to what happened:

```
$ python src/lookup.py uv
uv: 101 dependencies in its newest release on 2025-12-15, 94 scored

                     dependency  p_no_release  riskier_than_pct next_365_days
                 embed-manifest         0.589              66.0      released
       tracing-durations-export         0.447              54.0      released
                     rustc-hash         0.355              47.0      released
                       textwrap         0.310              43.0      released
                     axoupdater         0.303              42.0      released
          astral-version-ranges         0.279              40.0      released
                   tracing-tree         0.209              34.0    no release
...
not scored, already a year without a release: arrayvec, base64, dotenvy, dunce, futures, self-replace, walkdir
```

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), about 15 GB of disk and a
Prior Labs API token in `.env` as `TABPFN_TOKEN=...` for the API steps.

```
make setup       # environment from requirements.txt
make data        # download the dump (2.7 GB) and build the tables
make check       # split sizes and label rates for the three tasks
make features    # TabPFN-Rel's matrices for both schemas and the hand-built table
make baselines   # floors and LightGBM runs
make gnn         # GraphSAGE, in its own environment (about 35 minutes on CPU)
make estimate    # token estimate for every API run, spends nothing
make smoke       # one small API run, about 13k tokens
make run         # all API runs, about 4.5M tokens
make forecast    # about 0.39M tokens
make report      # results/report.md and results/scores.png, about 90 seconds
```

`make report` needs neither the data nor a token: it reads the saved
predictions in `results/`. Every run is appended to `results/runs.csv` and
skipped if its predictions exist, so `make run` can be stopped and restarted.
Token use is measured from the account counter around each run.

## Files

```
tasks/        database.yaml, database_unrolled.yaml, one YAML per task
src/          download.py, prepare.py, profile_data.py, check_task.py
              features_dfs.py, hand_features.sql, features_hand.py
              baselines.py, gnn.py, run.py, forecast.py, lookup.py, report.py
results/      runs.csv, preds/, labels/, importance/, forecast.csv, report.md
```

## Tokens and hardware

5,165,025 TabPFN tokens over 37 API runs, read from the account counter around
each run. One reading (443,997 for a run estimated at 114,235) most likely
includes other use of the same account; every other run came in at 1.05 to 1.25
times its estimate. One TabPFN-Rel run cost 31k to 243k tokens and took one to
two minutes. Feature synthesis runs locally: about 60
seconds per task for the plain schema and 100 for the unrolled one.

Hardware: Prior Labs API for TabPFN-4; everything else on an Apple M5 Pro
laptop with 64 GB of memory. tabpfn-rel 0.0.7, relarena 0.1.5,
tabpfn-client 0.11.6.

## Licence

Apache-2.0, see `LICENSE`.
