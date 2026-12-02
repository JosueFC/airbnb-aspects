"""DuckDB store for cleaned reviews and aspect labels.

Two tables:

- ``reviews(review_id, listing_id, date, text_clean, lang, route, emoji_count)``: one row
  per cleaned review. ``lang`` is the detected ISO 639-1 code ('und' when there is none) and
  ``route`` is en, es, other_supported or unknown (see ``aspects.language``).
- ``aspect_labels(review_id, source, aspect, label, model_version)``: one row per review,
  source, aspect and model version. ``source`` is teacher, gold or student. ``model_version``
  is required, so use a tag for gold labels too (for example 'gold-v1').

Both ``upsert_*`` functions insert new keys and replace existing ones, so they are safe to
re-run. The aspect and label values come from ``aspects.schema``.

The database file also holds labels that took effort to make (gold above all). The pipeline
never deletes rows, but do not delete the file to rebuild it without copying it first.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from aspects.schema import ASPECTS, LABELS

logger = logging.getLogger(__name__)

SOURCES = ("teacher", "gold", "student")
ROUTES = ("en", "es", "other_supported", "unknown")

REVIEW_COLUMNS = [
    "review_id",
    "listing_id",
    "date",
    "text_clean",
    "lang",
    "route",
    "emoji_count",
]
LABEL_COLUMNS = ["review_id", "source", "aspect", "label", "model_version"]
LABEL_KEY = ["review_id", "source", "aspect", "model_version"]

IN_MEMORY = ":memory:"


def _in_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def _schema_sql() -> list[str]:
    return [
        f"""
        CREATE TABLE IF NOT EXISTS reviews (
            review_id   BIGINT PRIMARY KEY,
            listing_id  BIGINT NOT NULL,
            date        DATE,
            text_clean  VARCHAR NOT NULL,
            lang        VARCHAR NOT NULL,
            route       VARCHAR NOT NULL CHECK (route IN ({_in_list(ROUTES)})),
            emoji_count INTEGER NOT NULL DEFAULT 0
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS aspect_labels (
            review_id     BIGINT NOT NULL,
            source        VARCHAR NOT NULL CHECK (source IN ({_in_list(SOURCES)})),
            aspect        VARCHAR NOT NULL CHECK (aspect IN ({_in_list(ASPECTS)})),
            label         VARCHAR NOT NULL CHECK (label IN ({_in_list(LABELS)})),
            model_version VARCHAR NOT NULL,
            PRIMARY KEY (review_id, source, aspect, model_version)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_reviews_listing ON reviews (listing_id)",
    ]


def init_db(path: str | Path = IN_MEMORY) -> duckdb.DuckDBPyConnection:
    """Open (creating it if needed) the database at ``path`` and make sure the tables exist.

    Pass ``':memory:'`` (the default) for a throwaway in-memory database. Safe to call on an
    existing file: tables and rows are left as they are.
    """
    target = str(path)
    if target != IN_MEMORY:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(target)
    for statement in _schema_sql():
        con.execute(statement)
    return con


def _require_columns(df: pd.DataFrame, needed: Sequence[str], what: str) -> None:
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{what} is missing columns {missing}; got {list(df.columns)}")


def upsert_reviews(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """Insert reviews, replacing rows that already have the same review_id. Returns len(df).

    ``df`` needs the columns review_id, listing_id, date, text_clean, lang, route and
    emoji_count (extra columns are ignored). review_id must be unique within ``df``.
    """
    _require_columns(df, REVIEW_COLUMNS, "reviews")
    if df.empty:
        return 0
    batch = df[REVIEW_COLUMNS]
    if batch["review_id"].duplicated().any():
        raise ValueError("reviews has duplicate review_id values")
    con.register("_incoming_reviews", batch)
    try:
        con.execute(
            """
            INSERT OR REPLACE INTO reviews
            SELECT CAST(review_id AS BIGINT), CAST(listing_id AS BIGINT), CAST(date AS DATE),
                   text_clean, lang, route, CAST(emoji_count AS INTEGER)
            FROM _incoming_reviews
            """
        )
    finally:
        con.unregister("_incoming_reviews")
    return len(batch)


def _check_values(df: pd.DataFrame, column: str, allowed: Sequence[str]) -> None:
    bad = sorted(set(df[column].astype(str)) - set(allowed))
    if bad:
        raise ValueError(f"unknown {column} values {bad}; allowed: {list(allowed)}")


def upsert_labels(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """Insert aspect labels, replacing rows with the same (review_id, source, aspect,
    model_version). Returns len(df).

    ``df`` needs review_id, source, aspect, label and model_version (extra columns are
    ignored). source, aspect and label are checked against the allowed values, every review_id
    must already be in ``reviews``, and the key must be unique within ``df``.
    """
    _require_columns(df, LABEL_COLUMNS, "aspect_labels")
    if df.empty:
        return 0
    batch = df[LABEL_COLUMNS]
    if batch["model_version"].isna().any() or (batch["model_version"].astype(str) == "").any():
        raise ValueError("model_version is required (use a tag such as 'gold-v1' for gold)")
    _check_values(batch, "source", SOURCES)
    _check_values(batch, "aspect", ASPECTS)
    _check_values(batch, "label", LABELS)
    if batch.duplicated(subset=LABEL_KEY).any():
        raise ValueError(f"aspect_labels has duplicate keys {LABEL_KEY}")

    con.register("_incoming_labels", batch)
    try:
        unknown = con.execute(
            """
            SELECT count(DISTINCT review_id) FROM _incoming_labels
            WHERE review_id NOT IN (SELECT review_id FROM reviews)
            """
        ).fetchone()
        if unknown and unknown[0]:
            raise ValueError(f"{unknown[0]} review_id values in the labels are not in reviews")
        con.execute(
            """
            INSERT OR REPLACE INTO aspect_labels
            SELECT CAST(review_id AS BIGINT), source, aspect, label, model_version
            FROM _incoming_labels
            """
        )
    finally:
        con.unregister("_incoming_labels")
    return len(batch)


def query(
    con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] | None = None
) -> pd.DataFrame:
    """Run ``sql`` (with optional ``?`` parameters) and return the result as a DataFrame."""
    return con.execute(sql, list(params) if params is not None else None).df()
