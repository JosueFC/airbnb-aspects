"""Exploratory data analysis: write docs/eda_<city>.md from a city config.

Usage:
    python scripts/eda.py --config configs/mexico_city.yaml

The report contains aggregate tables only. The "most frequent comments" table shows
exact strings, so it is limited to strings seen at least ``--min-count`` times and each
string is truncated. Reviewer names and IDs are never loaded (see aspects.ingest).
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from aspects.ingest import CityConfig, load_config, load_reviews

logger = logging.getLogger("eda")

# Emoji and pictographs. Variation selector and zero-width joiner are deliberately excluded
# so a sequence such as a heart + VS16 counts as one emoji character.
EMOJI_RE = re.compile("[\U0001f1e6-\U0001f1ff\U0001f300-\U0001faff☀-➿⬀-⯿⌀-⏿]")
NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")


def clean_comments(comments: pd.Series) -> pd.Series:
    """Non-null, non-empty comments (already stripped by ingest)."""
    s = comments.dropna().astype(str)
    return s[s.str.len() > 0]


def length_stats(comments: pd.Series) -> dict[str, float]:
    """Review length in words: min, median, 95th percentile (linear interpolation)."""
    words = clean_comments(comments).str.split().str.len()
    return {
        "min": float(words.min()),
        "median": float(words.median()),
        "p95": float(words.quantile(0.95)),
    }


def listing_stats(reviews: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """Reviews-per-listing summary and a bucketed distribution."""
    per_listing = reviews.groupby("listing_id").size()
    summary = {
        "listings": float(len(per_listing)),
        "min": float(per_listing.min()),
        "median": float(per_listing.median()),
        "mean": float(per_listing.mean()),
        "p95": float(per_listing.quantile(0.95)),
        "max": float(per_listing.max()),
    }
    bins = [0, 1, 5, 20, 100, float("inf")]
    labels = ["1", "2-5", "6-20", "21-100", ">100"]
    buckets = pd.cut(per_listing, bins=bins, labels=labels).value_counts().reindex(labels)
    table = pd.DataFrame(
        {"listings": buckets.astype(int), "share": buckets / len(per_listing)},
    ).reset_index(names="reviews_per_listing")
    return summary, table


def duplicate_stats(comments: pd.Series) -> dict[str, float]:
    """Share of non-empty comments whose exact string occurs more than once."""
    s = clean_comments(comments)
    counts = s.value_counts()
    dup = counts[counts > 1]
    return {
        "non_empty": float(len(s)),
        "rows_in_duplicate_groups": float(dup.sum()),
        "share": float(dup.sum() / len(s)) if len(s) else 0.0,
        "distinct_duplicated_strings": float(len(dup)),
    }


def char_stats(comments: pd.Series) -> dict[str, float]:
    """Shares of non-ASCII and emoji characters, and of reviews containing them."""
    s = clean_comments(comments)
    total_chars = int(s.str.len().sum())
    non_ascii_chars = int(s.str.count(NON_ASCII_RE).sum())
    emoji_chars = int(s.str.count(EMOJI_RE).sum())
    n = len(s)
    return {
        "chars": float(total_chars),
        "non_ascii_char_share": non_ascii_chars / total_chars if total_chars else 0.0,
        "emoji_char_share": emoji_chars / total_chars if total_chars else 0.0,
        "reviews_with_non_ascii": float(s.str.contains(NON_ASCII_RE).sum() / n) if n else 0.0,
        "reviews_with_emoji": float(s.str.contains(EMOJI_RE).sum() / n) if n else 0.0,
    }


def top_strings(comments: pd.Series, n: int = 30, min_count: int = 5) -> tuple[pd.DataFrame, float]:
    """The n most frequent exact comments with count >= min_count, and the share they cover."""
    s = clean_comments(comments)
    counts = s.value_counts()
    counts = counts[counts >= min_count].head(n)
    table = pd.DataFrame({"comment": counts.index, "count": counts.to_numpy()})
    table["share"] = table["count"] / len(s) if len(s) else 0.0
    table["cumulative_share"] = table["share"].cumsum()
    coverage = float(table["count"].sum() / len(s)) if len(s) else 0.0
    return table, coverage


def _cell(text: str, max_chars: int = 100) -> str:
    """Make a string safe and short for a markdown table cell."""
    text = " ".join(text.split())
    if len(text) > max_chars:
        text = text[: max_chars - 1] + "…"
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"
    return str(value)


def md_table(df: pd.DataFrame, pct_cols: Sequence[str] = ()) -> str:
    """Render a DataFrame as a markdown table; pct_cols are formatted as percentages."""
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [f"{row[c] * 100:.2f}%" if c in pct_cols else _fmt(row[c]) for c in df.columns]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def kv_table(items: dict[str, object], pct_keys: Sequence[str] = ()) -> str:
    df = pd.DataFrame(
        {
            "metric": list(items.keys()),
            "value": [
                f"{v * 100:.2f}%" if k in pct_keys else _fmt(v)  # type: ignore[operator]
                for k, v in items.items()
            ],
        }
    )
    return md_table(df)


def build_report(
    config: CityConfig, reviews: pd.DataFrame, top_n: int = 30, min_count: int = 5
) -> str:
    """Compose the full markdown report."""
    comments = reviews["comments"]
    n_total = len(reviews)
    n_empty = n_total - len(clean_comments(comments))
    date_min = pd.Timestamp(reviews["date"].min()).date()
    date_max = pd.Timestamp(reviews["date"].max()).date()

    lengths = length_stats(comments)
    per_listing, buckets = listing_stats(reviews)
    dups = duplicate_stats(comments)
    chars = char_stats(comments)
    top, coverage = top_strings(comments, n=top_n, min_count=min_count)

    parts = [
        f"# EDA: {config.city}",
        "",
        f"Source: `{Path(config.raw_dir) / 'reviews.csv.gz'}`. Generated by `scripts/eda.py`; "
        "do not edit by hand.",
        "",
        "## Overview",
        "",
        kv_table(
            {
                "reviews": float(n_total),
                "listings with reviews": per_listing["listings"],
                "null or empty comments": float(n_empty),
                "first review date": str(date_min),
                "last review date": str(date_max),
            }
        ),
        "",
        "## Review length (words)",
        "",
        "Non-empty comments only. The 95th percentile uses linear interpolation.",
        "",
        kv_table(lengths),
        "",
        "## Reviews per listing",
        "",
        kv_table(per_listing),
        "",
        md_table(buckets, pct_cols=["share"]),
        "",
        "## Exact duplicate comments",
        "",
        "Share of non-empty comments whose exact string appears more than once.",
        "",
        kv_table(dups, pct_keys=["share"]),
        "",
        "## Non-ASCII and emoji",
        "",
        "Non-ASCII includes accented letters (expected in Spanish) as well as emoji.",
        "",
        kv_table(chars, pct_keys=[k for k in chars if k.endswith("share") or "reviews_with" in k]),
        "",
        f"## Top {top_n} most frequent exact comments",
        "",
        f"Only strings seen at least {min_count} times are listed, truncated to 100 characters. "
        f"Together the listed strings cover {coverage * 100:.2f}% of non-empty comments. "
        "Use this table to pick cancellation patterns for `src/aspects/patterns.py`.",
        "",
    ]
    if top.empty:
        parts.append("_No comment string reaches the minimum count._")
    else:
        shown = top.assign(comment=top["comment"].map(_cell))
        shown.insert(0, "rank", range(1, len(shown) + 1))
        parts.append(md_table(shown, pct_cols=["share", "cumulative_share"]))
    parts.append("")
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write docs/eda_<city>.md for a city config.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--min-count", type=int, default=5)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    reviews = load_reviews(config)
    report = build_report(config, reviews, top_n=args.top_n, min_count=args.min_count)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"eda_{config.city}.md"
    out.write_text(report, encoding="utf-8")
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
