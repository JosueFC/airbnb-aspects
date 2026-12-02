# Airbnb aspect-based sentiment

[![CI](https://github.com/JosueFC/airbnb-aspects/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JosueFC/airbnb-aspects/actions/workflows/ci.yml)

Aspect-based sentiment extraction for Airbnb reviews (Mexico City, New Orleans), comparing an
open-weight LLM teacher with a small distilled encoder. Budget: $0.

For each review the system says, per aspect (cleanliness, check_in, noise, wifi,
listing_accuracy, host_responsiveness, climate_comfort, location, value), whether it is
absent, positive, negative or mixed. The headline metric is recall on negative aspects, above
all polite negatives.

Status: the data side is built (ingest, cleaning, language routing, DuckDB store). The
teacher, student, evaluation and benchmark modules are placeholders. Decisions are in
`docs/log.md`, deferred ideas in `docs/ideas.md`.

## Setup

Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest
ruff check .
ruff format --check .
```

`make test` and `make lint` run the same checks where `make` is installed. The install
downloads the language detector (lingua, about 170 MB). The `[ml]` extra (torch,
transformers, ...) is only needed for `aspects.baseline` and later modules:
`pip install -e ".[ml]"`.

GitHub Actions runs the same three checks (Python 3.11) on every push and pull request.

## Data

Download `reviews.csv.gz` and `listings.csv.gz` for each city from
[Inside Airbnb](https://insideairbnb.com/get-the-data/) (CC BY 4.0) and keep them gzipped:

```text
data/raw/mexico_city/reviews.csv.gz
data/raw/mexico_city/listings.csv.gz
data/raw/new_orleans/reviews.csv.gz
data/raw/new_orleans/listings.csv.gz
```

The city configs are `configs/mexico_city.yaml` and `configs/new_orleans.yaml`. Paths in them
are relative, so run every command from the repository root. `data/` is never committed.
Reviewer names and reviewer IDs are never read.

To check the reader without the real data, run it on the synthetic fixtures:

```bash
python -m aspects.ingest --config tests/fixtures/config.yaml
```

## Run the pipeline

```bash
python -m aspects.pipeline --config configs/mexico_city.yaml
```

This runs three steps and prints the review counts per route when it finishes:

1. `clean`: reads the raw files, filters and normalizes the reviews
   (`data/processed/<city>/reviews_clean.parquet`).
2. `language`: detects the language and routes each review
   (`data/processed/<city>/reviews_language.parquet`). Mexico City takes several minutes;
   progress is saved per chunk, so an interrupted run resumes.
3. `store`: loads the result into `data/processed/<city>/airbnb.duckdb`.

Run only some steps with `--steps`, for example `--steps language,store`. Re-running is safe.
The database is only ever upserted into, never emptied. Once it holds gold labels, copy the
file somewhere safe from time to time, because git does not track `data/`.

## Modules

| Module | What it does | Run |
| --- | --- | --- |
| `aspects.ingest` | Reads reviews and listings with DuckDB, without reviewer names or IDs | `python -m aspects.ingest --config <cfg>` |
| `aspects.preprocess` | Drops auto-generated and too-short reviews, normalizes text, counts emoji | `python -m aspects.preprocess --config <cfg>` |
| `aspects.language` | Detects language (lingua) and routes to en, es, other_supported or unknown | `python -m aspects.language --config <cfg>` |
| `aspects.store` | DuckDB tables `reviews` and `aspect_labels` (teacher, gold, student) | used by the pipeline |
| `aspects.pipeline` | Runs clean, language and store for one city | `python -m aspects.pipeline --config <cfg>` |
| `aspects.schema` | The nine aspects, the four labels, the `ReviewAspects` contract | imported |
| `aspects.patterns` | Regexes for cancellation reviews (not used in cleaning yet) | imported |
| `aspects.baseline` | Off-the-shelf sentiment model on a review sample (needs `[ml]`) | `python -m aspects.baseline --config <cfg>` |
| `scripts/eda.py` | Writes `docs/eda_<city>.md`, which is gitignored | `python scripts/eda.py --config <cfg>` |
| `scripts/sample_examples.py` | Prints example reviews per aspect for the labeling guide | `python scripts/sample_examples.py --config <cfg>` |
| `aspects.gold`, `teacher`, `evaluate`, `benchmark`, `student` | Placeholders, not written yet | |

Labeling rules are in `docs/labeling_guide.md` and the taxonomy decision in
`docs/decisions/001-taxonomy.md`.
