"""Ingest Inside Airbnb reviews and listings with DuckDB.

Reviewer names and IDs are never selected into the output: only the columns we need are
projected, so they never reach a DataFrame, a log line or disk.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from collections.abc import Sequence
from pathlib import Path, PurePath

import duckdb
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

REVIEWS_FILE = "reviews.csv.gz"
LISTINGS_FILE = "listings.csv.gz"

REVIEW_COLUMNS = ["listing_id", "review_id", "date", "comments"]
LISTING_COLUMNS = [
    "id",
    "name",
    "neighbourhood_cleansed",
    "room_type",
    "number_of_reviews",
    "review_scores_rating",
]


class CityConfig(BaseModel):
    """Per-city config loaded from configs/<city>.yaml."""

    model_config = ConfigDict(extra="allow")

    city: str
    raw_dir: Path
    processed_dir: Path
    seed: int = 42


class ReviewStats(BaseModel):
    """Summary of a loaded reviews table."""

    n_rows: int
    n_listings: int
    date_min: dt.date | None
    date_max: dt.date | None
    n_null_or_empty_comments: int


def load_config(path: str | Path) -> CityConfig:
    """Read a city YAML config."""
    with open(path, encoding="utf-8") as fh:
        return CityConfig.model_validate(yaml.safe_load(fh))


def _sql_path(path: PurePath) -> str:
    """Path string for DuckDB: forward slashes, since backslashes can break its file lookup."""
    return path.as_posix()


def _raw_file(config: CityConfig, name: str) -> Path:
    path = Path(config.raw_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path} (data is not downloaded by this code)")
    return path


def _require_columns(con: duckdb.DuckDBPyConnection, path: Path, needed: Sequence[str]) -> None:
    cols = {
        row[0]
        for row in con.execute(
            "DESCRIBE SELECT * FROM read_csv(?, header=true, sample_size=-1)", [_sql_path(path)]
        ).fetchall()
    }
    missing = [c for c in needed if c not in cols]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")


def load_reviews(config: CityConfig) -> pd.DataFrame:
    """Load reviews with columns listing_id, review_id, date, comments.

    Reviewer ID and name are never selected. Dates are parsed, comments are stripped (NULL
    stays NULL; empty strings are kept so they can be counted).
    """
    path = _raw_file(config, REVIEWS_FILE)
    con = duckdb.connect()
    try:
        _require_columns(con, path, ["listing_id", "id", "date", "comments"])
        df = con.execute(
            """
            SELECT
                listing_id::BIGINT AS listing_id,
                id::BIGINT AS review_id,
                CAST(date AS DATE) AS date,
                trim(comments) AS comments
            FROM read_csv(?, header=true, sample_size=-1, types={'comments': 'VARCHAR'})
            """,
            [_sql_path(path)],
        ).df()
    finally:
        con.close()
    return df[REVIEW_COLUMNS]


def load_listings(config: CityConfig) -> pd.DataFrame:
    """Load listings, keeping only the columns the pipeline needs."""
    path = _raw_file(config, LISTINGS_FILE)
    con = duckdb.connect()
    try:
        _require_columns(con, path, LISTING_COLUMNS)
        cols = ", ".join(LISTING_COLUMNS)
        df = con.execute(
            f"SELECT {cols} FROM read_csv(?, header=true, sample_size=-1)",
            [_sql_path(path)],
        ).df()
    finally:
        con.close()
    return df


def summarize_reviews(reviews: pd.DataFrame) -> ReviewStats:
    """Row count, date range and count of null or empty comments."""
    comments = reviews["comments"]
    empty = comments.isna() | (comments.astype("string").str.len().fillna(0) == 0)
    dates = reviews["date"]
    return ReviewStats(
        n_rows=len(reviews),
        n_listings=int(reviews["listing_id"].nunique()),
        date_min=None if dates.empty else pd.Timestamp(dates.min()).date(),
        date_max=None if dates.empty else pd.Timestamp(dates.max()).date(),
        n_null_or_empty_comments=int(empty.sum()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest Inside Airbnb data and log a summary.")
    parser.add_argument("--config", required=True, type=Path, help="Path to a city YAML config.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    reviews = load_reviews(config)
    listings = load_listings(config)
    stats = summarize_reviews(reviews)

    logger.info("city=%s raw_dir=%s", config.city, config.raw_dir)
    logger.info("reviews rows=%d listings_with_reviews=%d", stats.n_rows, stats.n_listings)
    logger.info("listings rows=%d", len(listings))
    logger.info("review date range: %s to %s", stats.date_min, stats.date_max)
    logger.info("null or empty comments: %d", stats.n_null_or_empty_comments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
