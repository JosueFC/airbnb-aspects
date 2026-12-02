"""Run the whole data pipeline for one city and store the result in DuckDB.

Steps, in order (each can be run on its own with ``--steps``):

1. ``clean``: ``aspects.preprocess`` (reads the raw CSVs through ``aspects.ingest``, filters
   and normalizes) -> ``<processed_dir>/reviews_clean.parquet``.
2. ``language``: ``aspects.language`` (detect and route, resumable)
   -> ``<processed_dir>/reviews_language.parquet``.
3. ``store``: join the two files and upsert them into the ``reviews`` table of
   ``<processed_dir>/airbnb.duckdb`` (see ``aspects.store``).

Usage:
    python -m aspects.pipeline --config configs/mexico_city.yaml
    python -m aspects.pipeline --config configs/mexico_city.yaml --steps store

Re-running is safe: the database is only ever upserted into, so labels already stored are
kept. Reviews that are no longer in the cleaned file stay in the database and are counted in
the log.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import duckdb
import pandas as pd

from aspects import language, store
from aspects.ingest import CityConfig, load_config

logger = logging.getLogger(__name__)

STEPS = ("clean", "language", "store")
DB_FILE = "airbnb.duckdb"
CHUNK_VECTORS = 100  # DuckDB vectors per fetch, about 200k rows

Cleaner = Callable[[], None]


def db_path(config: CityConfig) -> Path:
    return Path(config.processed_dir) / DB_FILE


def _default_cleaner(config_path: Path) -> Cleaner:
    def clean() -> None:
        from aspects import preprocess

        entry = getattr(preprocess, "main", None)
        if entry is None:
            raise RuntimeError("aspects.preprocess has no main(); is preprocess merged?")
        code = entry(["--config", str(config_path)])
        if code not in (0, None):
            raise RuntimeError(f"aspects.preprocess exited with code {code}")

    return clean


def _require(path: Path, step: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the '{step}' step first.")
    return path


def build_store(config: CityConfig, con: duckdb.DuckDBPyConnection | None = None) -> int:
    """Upsert reviews_clean.parquet joined with reviews_language.parquet into ``reviews``.

    Returns the number of reviews written. Opens ``airbnb.duckdb`` unless ``con`` is given
    (tests pass an in-memory connection).
    """
    out_dir = Path(config.processed_dir)
    clean = _require(out_dir / language.INPUT_FILE, "clean").as_posix()
    lang = _require(out_dir / language.OUTPUT_FILE, "language").as_posix()

    own = con is None
    db = con if con is not None else store.init_db(db_path(config))
    src = duckdb.connect()
    try:
        n_clean = src.execute("SELECT count(*) FROM read_parquet(?)", [clean]).fetchone()
        joined = src.execute(
            """
            SELECT count(*) FROM read_parquet(?) c
            JOIN read_parquet(?) l USING (review_id)
            """,
            [clean, lang],
        ).fetchone()
        total = int(n_clean[0]) if n_clean else 0
        matched = int(joined[0]) if joined else 0
        if matched != total:
            raise ValueError(
                f"{total - matched} cleaned reviews have no language row; "
                "re-run the 'language' step"
            )

        result = src.execute(
            """
            SELECT c.review_id, c.listing_id, c.date, c.comments AS text_clean,
                   l.language AS lang, l.route, c.emoji_count
            FROM read_parquet(?) c JOIN read_parquet(?) l USING (review_id)
            ORDER BY c.review_id
            """,
            [clean, lang],
        )
        written = 0
        while True:
            chunk: pd.DataFrame = result.fetch_df_chunk(CHUNK_VECTORS)
            if chunk.empty:
                break
            written += store.upsert_reviews(db, chunk)
            logger.info("stored %d / %d reviews", written, total)

        src.register("_ids", db.execute("SELECT review_id FROM reviews").df())
        stale = src.execute(
            """
            SELECT count(*) FROM _ids WHERE review_id NOT IN
                (SELECT review_id FROM read_parquet(?))
            """,
            [clean],
        ).fetchone()
        if stale and stale[0]:
            logger.warning(
                "%d reviews in the database are not in the cleaned file (kept)", stale[0]
            )
    finally:
        src.close()
        if own:
            db.close()
    return written


def summarize(con: duckdb.DuckDBPyConnection) -> str:
    """Row counts per route and per label source, as printable text."""
    routes = store.query(
        con,
        "SELECT route, count(*) AS n FROM reviews GROUP BY route ORDER BY n DESC",
    )
    labels = store.query(
        con,
        "SELECT source, count(*) AS n FROM aspect_labels GROUP BY source ORDER BY source",
    )
    total = int(routes["n"].sum()) if len(routes) else 0
    lines = [f"{total:,} reviews in the database", "", "Routes:"]
    for route, n in zip(routes["route"], routes["n"], strict=True):
        lines.append(f"  {route:<18} {int(n):>10,}  {int(n) / total:>7.2%}")
    lines += ["", "Labels:"]
    if labels.empty:
        lines.append("  none yet")
    for source, n in zip(labels["source"], labels["n"], strict=True):
        lines.append(f"  {source:<18} {int(n):>10,}")
    return "\n".join(lines)


def run(
    config: CityConfig,
    steps: Sequence[str] = STEPS,
    config_path: Path | None = None,
    detector: language.Detector | None = None,
    cleaner: Cleaner | None = None,
    show_progress: bool = True,
) -> Path:
    """Run the chosen steps in pipeline order and return the database path.

    ``config_path`` is needed for the ``clean`` step (it calls the preprocess CLI) unless a
    ``cleaner`` is given. ``detector`` replaces the lingua detector (used by tests).
    """
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"unknown steps {unknown}; choose from {list(STEPS)}")
    chosen = [s for s in STEPS if s in steps]  # always run in pipeline order

    if "clean" in chosen:
        if cleaner is None:
            if config_path is None:
                raise ValueError("the 'clean' step needs config_path or a cleaner")
            cleaner = _default_cleaner(config_path)
        logger.info("step 1/3: clean")
        cleaner()
    if "language" in chosen:
        logger.info("step 2/3: language")
        language.run(config, detector=detector, show_progress=show_progress)
    if "store" in chosen:
        logger.info("step 3/3: store")
        build_store(config)
    return db_path(config)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ingest, clean, language and store.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--steps",
        default=",".join(STEPS),
        help=f"comma-separated subset of {', '.join(STEPS)} (default: all)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    path = run(config, steps=steps, config_path=args.config)
    if "store" in steps:
        con = store.init_db(path)
        try:
            print(summarize(con))
        finally:
            con.close()
        print(f"\nDatabase: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
