"""Cleaning only: filter auto-generated reviews, normalize text, drop short and duplicate rows.

No language logic lives here. Every function is pure and deterministic: it returns a new
DataFrame, never modifies its input, and logs how many rows it removed.

Usage:
    python -m aspects.preprocess --config configs/mexico_city.yaml

The CLI reads the raw reviews through ``aspects.ingest`` (reviewer names and IDs are already
dropped there) and writes ``<processed_dir>/reviews_clean.parquet`` with listing_id,
review_id, date, comments and emoji_count.
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd
from pydantic import BaseModel, Field

from aspects.ingest import CityConfig, load_config, load_reviews
from aspects.patterns import compile_patterns

logger = logging.getLogger(__name__)

CLEAN_FILE = "reviews_clean.parquet"
MAX_REPEAT = 3

_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_WS_RE = re.compile(r"\s+")
# A non-digit, non-space character (plus an optional emoji variation selector) repeated 4+ times.
# Digits are excluded so numbers such as 100000 are kept intact.
_REPEAT_RE = re.compile(r"((?!\d)\S️?)\1{3,}")

# One flag (two regional indicators) or one pictograph. Skin-tone modifiers (U+1F3FB-1F3FF),
# variation selectors and zero-width joiners are not counted, so a thumbs-up with a skin
# tone is one emoji. Each pictograph in a joined (ZWJ) sequence counts separately.
_EMOJI_RE = re.compile(
    "[\U0001f1e6-\U0001f1ff]{2}|[\U0001f300-\U0001f3fa\U0001f400-\U0001faff☀-➿⬀-⯿⌀-⏿]"
)


class PreprocessSettings(BaseModel):
    """Settings read from the ``preprocess:`` block of a city config."""

    min_words: int = Field(default=3, ge=1)


class StepCount(BaseModel):
    """Rows before and after one cleaning step."""

    step: str
    before: int
    after: int

    @property
    def removed(self) -> int:
        return self.before - self.after


def settings_from_config(config: CityConfig) -> PreprocessSettings:
    """Read the optional ``preprocess:`` block of the city config, with defaults."""
    extra = config.model_extra or {}
    return PreprocessSettings.model_validate(extra.get("preprocess") or {})


# ---- text-level helpers ---------------------------------------------------------------


def normalize_text(text: str) -> str:
    """NFKC, strip HTML tags (such as <br/>), unescape entities, collapse whitespace,
    and limit any repeated character to 3. Emoji are kept. Idempotent."""
    text = unicodedata.normalize("NFKC", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text).strip()
    return _REPEAT_RE.sub(lambda m: m.group(1) * MAX_REPEAT, text)


def count_emojis(text: str) -> int:
    """Number of emoji in the text (a flag counts once; modifiers and joiners do not)."""
    return len(_EMOJI_RE.findall(text))


# ---- DataFrame steps ------------------------------------------------------------------


def _log_removed(step: str, before: int, after: int) -> None:
    logger.info("%s: removed %d of %d rows (%d left)", step, before - after, before, after)


def filter_auto_generated(
    df: pd.DataFrame, patterns: Sequence[str | re.Pattern[str]] | None = None
) -> pd.DataFrame:
    """Drop reviews whose comment matches any auto-generated (cancellation) pattern.

    Defaults to ``aspects.patterns.CANCELLATION_PATTERNS``. Run this on raw text, before
    normalization.
    """
    compiled = (
        compile_patterns()
        if patterns is None
        else [p if isinstance(p, re.Pattern) else re.compile(p) for p in patterns]
    )
    text = df["comments"].fillna("")
    matched = text.map(lambda t: any(p.search(t) for p in compiled))
    out = df[~matched].copy()
    _log_removed("filter_auto_generated", len(df), len(out))
    return out


def drop_too_short(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    """Drop reviews with fewer than ``min_words`` whitespace-separated words (null counts as 0)."""
    words = df["comments"].fillna("").str.split().str.len()
    out = df[words >= min_words].copy()
    _log_removed(f"drop_too_short(min_words={min_words})", len(df), len(out))
    return out


def drop_duplicates_per_listing(df: pd.DataFrame) -> pd.DataFrame:
    """Within each listing, keep the earliest of reviews with identical comments.

    "Earliest" is by date then review_id, so the result does not depend on row order. The
    original row order of the kept rows is preserved.
    """
    base = df.reset_index(drop=True)
    ordered = base.sort_values(["date", "review_id"], kind="mergesort")
    kept = ordered.drop_duplicates(subset=["listing_id", "comments"], keep="first")
    out = base[base.index.isin(kept.index)].copy()
    _log_removed("drop_duplicates_per_listing", len(df), len(out))
    return out


def add_emoji_count(df: pd.DataFrame) -> pd.DataFrame:
    """Add an emoji_count column. The emoji stay in the text."""
    out = df.copy()
    out["emoji_count"] = out["comments"].fillna("").map(count_emojis).astype("int64")
    return out


def preprocess(
    df: pd.DataFrame,
    settings: PreprocessSettings | None = None,
    patterns: Sequence[str | re.Pattern[str]] | None = None,
) -> tuple[pd.DataFrame, list[StepCount]]:
    """Run all cleaning steps in order and return the cleaned rows plus per-step counts."""
    settings = settings or PreprocessSettings()
    steps: list[StepCount] = []

    def record(name: str, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
        steps.append(StepCount(step=name, before=len(before), after=len(after)))
        return after

    current = df.copy()
    current = record("filter_auto_generated", current, filter_auto_generated(current, patterns))
    current["comments"] = current["comments"].fillna("").map(normalize_text)
    current = record("drop_too_short", current, drop_too_short(current, settings.min_words))
    current = record("drop_duplicates_per_listing", current, drop_duplicates_per_listing(current))
    current = add_emoji_count(current).reset_index(drop=True)
    return current, steps


# ---- I/O and CLI ----------------------------------------------------------------------


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to parquet with DuckDB, atomically (temp file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    con = duckdb.connect()
    try:
        con.register("df", df)
        target = tmp.as_posix().replace("'", "''")
        con.execute(f"COPY df TO '{target}' (FORMAT PARQUET)")
    finally:
        con.close()
    os.replace(tmp, path)


def format_steps(steps: Sequence[StepCount]) -> str:
    """Plain-text table of per-step removal counts."""
    lines = [f"{'step':<30}{'before':>12}{'removed':>12}{'after':>12}"]
    for s in steps:
        lines.append(f"{s.step:<30}{s.before:>12,}{s.removed:>12,}{s.after:>12,}")
    return "\n".join(lines)


def run(config: CityConfig, write: bool = True) -> tuple[pd.DataFrame, list[StepCount]]:
    """Load the raw reviews, clean them and (optionally) write reviews_clean.parquet."""
    cleaned, steps = preprocess(load_reviews(config), settings_from_config(config))
    if write:
        out = Path(config.processed_dir) / CLEAN_FILE
        _write_parquet(cleaned[["listing_id", "review_id", "date", "comments", "emoji_count"]], out)
        logger.info("wrote %s (%d rows)", out, len(cleaned))
    return cleaned, steps


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean reviews and write reviews_clean.parquet.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--no-write", action="store_true", help="Print counts only.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    _, steps = run(config, write=not args.no_write)
    print(format_steps(steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
