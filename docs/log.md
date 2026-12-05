# Log

Assumptions and decisions. Newest last.

- Scaffold: the brief references `CLAUDE.md`, but only the pasted brief was available, so the
  layout was taken from it. Module files under `src/aspects/` are docstring-only placeholders.
- Scaffold: first commit is on `main` as requested; later work goes on `feat/<module>` branches.
- Scaffold: runtime dependency versions use compatible ranges in `pyproject.toml`; exact pins
  (lock file) are not generated yet because nothing is installed beyond the dev tools.
- Scaffold: the pre-commit ruff hook rev is pinned to v0.5.7; it has not been run here
  because `pre-commit` is not installed in this environment.
- Ingest: `CityConfig` (Pydantic) lives in `ingest.py` for now because `schema.py` is a later task; move it when `feat/schema` lands.
- Ingest: `reviewer_id` and `reviewer_name` are never selected from the CSV, so they never reach memory beyond DuckDB's parser, logs or disk.
- Ingest: empty-string comments are kept (after trim) so they can be counted; DuckDB reads an empty CSV field as NULL, so both count as "null or empty". Dropping them is left to preprocess.
- Ingest: `raw_dir` is resolved relative to the current working directory, so run the CLI from the repo root.
- Ingest: fixtures are committed as `.csv.gz` under `tests/fixtures/raw/` (fully synthetic, fake reviewer names) with `tests/fixtures/config.yaml`.
- EDA: `scripts/` is not in the original repo layout; it was created because the task names `scripts/eda.py`. The EDA logic lives in that file, not `src/`, as asked; move it to `src/aspects/` if you want it reusable.
- EDA: the top-strings table is the only place exact review text appears in the report. To respect "never publish full review text", it lists only strings seen at least `--min-count` times (default 5), truncated to 100 characters. Check `docs/eda_<city>.md` before committing it.
- EDA: "exact duplicate share" = share of non-empty comments whose exact string occurs more than once (all copies counted). Strings are compared after the strip done in ingest, with no case folding.
- EDA: emoji characters are counted by Unicode range and exclude variation selectors and zero-width joiners. Non-ASCII includes accented Spanish letters.
- EDA: `src/aspects/patterns.py` ships five starting regexes, all marked TODO-verify. Replace them after reading the top-strings table.
- Ingest fix: paths are passed to DuckDB with forward slashes (`Path.as_posix()`); on Windows a backslash path made DuckDB report "No files found" for a file that exists.
- EDA (Mexico City, 1,795,294 reviews): no automated cancellation postings found. 3,166 reviews mention "cancel", all real opinions; the starter patterns match 1 review (0.0001%). `patterns.py` is kept but not used in preprocessing. Re-check on New Orleans.
- Baseline: no custom model given, so the default is cardiffnlp/twitter-xlm-roberta-base-sentiment. Output labels are lower-cased and used as the model names them (expected: negative, neutral, positive), not remapped.
- Baseline: sample is random over non-empty comments, with no filtering of junk like "." (4,049 in Mexico City). tqdm added to core deps for the progress bar. Parquet is written through DuckDB, so pyarrow is not needed.
- Baseline: not yet run against the real model; the first CLI run on real data is the check.
- Schema: ASPECTS/LABELS tuples are the single source; Aspect/Label are StrEnums built from them. Vector order = ASPECTS order, label ids = LABELS order; changing either invalidates saved vectors.
- Schema: to_vector/from_vector are methods on ReviewAspects; json_schema() is a module function. Evidence is optional and not included in vectors.
- Schema: enums are created with the functional API, so type checkers (not used here) may not see members like Aspect.wifi. Swap to explicit classes if you add pyright/mypy.
- Labeling guide: no processed city file exists yet, so sample_examples.py reads raw reviews via ingest by default, or a parquet with review_id and comments via --input once preprocess exists.
- Labeling guide: all rules in docs/labeling_guide.md are drafts for the labeler to edit. Keywords are hints for finding examples only, never labels.
- Labeling guide: the script prints to the terminal only and switches stdout to UTF-8 so emoji do not crash on Windows. Examples are not guaranteed to be disjoint from the future gold set.
- Preprocess: step order is filter_auto_generated (on raw text) -> normalize -> drop_too_short -> drop_duplicates_per_listing -> emoji_count. emoji_count is computed on normalized text, so a run of 5 identical emoji counts as 3.
- Preprocess: min_words defaults to 3 (config preprocess.min_words). This drops "." and two-word reviews such as "Todo bien", which carry almost no aspect signal but are common. Revisit when choosing the gold sampling frame.
- Preprocess: duplicates are exact after normalization, no case folding, scoped to one listing. The same text in another listing is kept.
- Preprocess: the CLI writes reviews_clean.parquet via DuckDB. The emoji regex and the parquet writer duplicate small pieces of scripts/eda.py and baseline.py.
- Language: the three py3langid lines above (library choice, es/en/other routes, route_aliases results) are superseded by the lingua lines below.
- Language: py3langid chosen (free, deterministic, pure Python, ~25k texts/s). Reviews are reduced to letters before detection; mixed-language reviews get their dominant language.
- Language: routes are es / en / other; 'und' (fewer than 3 letters) goes to other. Low confidence (<0.5) sets low_confidence but never changes the route. New Orleans uses the same primary [es, en] for now; change language.primary in its config if needed.
- Language: output holds ids and language fields only, no review text. The parquet helpers are a third copy of the same small functions (see docs/ideas.md).
- Language (Mexico City): es 63.06%, en 34.23%, other 2.71%, low confidence 2.85%. gl (5,578) and an (3,276) are short informal Spanish misdetected at confidence 0.2-0.58; routed to es via language.route_aliases. New Orleans: check its detected languages before reusing these aliases.
- Language: lingua restricted to config language.languages; confidence = top value among them. Routes: en, es, other_supported (any other configured language), unknown (confidence < 0.6, fewer than 2 letter-containing words, no letters, or language outside the list). Out-of-list languages can be forced into a configured one with high confidence (Danish -> de); add them to the list if they matter.
- Language: top confidence below 0.05 is reported as 'und'. Thresholds are applied at write time, so retuning them needs no re-detection; changing the language list does.
- Language: short reviews score low in lingua (es/en often 0.4-0.6), and Spanish is often scored as pt at 0.4-0.6. So min_confidence is 0.6 for other languages but 0.4 for en/es (min_confidence_by_language). 0.4 is a guess, checked on a sample of 25 unknown reviews only.
- Store: reviews table keyed by review_id; aspect_labels keyed by (review_id, source, aspect, model_version); model_version is required (gold uses a tag like gold-v1). Labels must reference an existing review.
- Pipeline: only upserts, never deletes. The database file holds gold labels, so copy it before deleting it. Listings are not stored yet.
