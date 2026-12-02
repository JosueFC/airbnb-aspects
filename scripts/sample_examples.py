"""Print random example reviews per aspect, found with keyword hints, for the labeling guide.

Usage:
    python scripts/sample_examples.py --config configs/mexico_city.yaml
    python scripts/sample_examples.py --config configs/mexico_city.yaml --aspect wifi -n 20

Reviews come from ``--input`` (a parquet file with review_id and comments, e.g. a processed
city file) or, if not given, straight from the raw ingest. Keywords are hints for finding
examples only: this script never assigns labels. Output goes to the terminal only, so no
review text is written to disk. Reviewer names and IDs are never loaded.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from aspects.ingest import load_config, load_reviews
from aspects.schema import ASPECTS

LANGUAGES = ("en", "es")
Example = tuple[int, str, list[str]]  # review_id, text, matched keyword hints


def normalize(text: str) -> str:
    """Lower-case and strip accents so 'Anfitrión' matches 'anfitrion'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def load_keywords(path: Path) -> dict[str, list[str]]:
    """Read the keyword YAML and check it covers exactly the aspects in schema.py."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if set(raw) != set(ASPECTS):
        missing = sorted(set(ASPECTS) - set(raw))
        unknown = sorted(set(raw) - set(ASPECTS))
        raise ValueError(
            f"keyword aspects differ from schema.py: missing={missing} unknown={unknown}"
        )
    out: dict[str, list[str]] = {}
    for aspect in ASPECTS:
        words: list[str] = []
        for lang in LANGUAGES:
            lang_words = raw[aspect].get(lang) or []
            if not lang_words:
                raise ValueError(f"no '{lang}' keywords for aspect '{aspect}'")
            words += [normalize(str(w)) for w in lang_words]
        out[aspect] = words
    return out


def compile_pattern(words: Sequence[str]) -> re.Pattern[str]:
    """Whole-word alternation; a trailing * means 'any word ending'."""
    parts = []
    for w in words:
        if w.endswith("*"):
            parts.append(re.escape(w[:-1]) + r"\w*")
        else:
            parts.append(re.escape(w))
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")


def find_examples(
    reviews: pd.DataFrame,
    patterns: dict[str, re.Pattern[str]],
    n: int,
    seed: int,
    min_words: int = 5,
    chunk_size: int = 20_000,
    max_scan: int = 500_000,
) -> tuple[dict[str, list[Example]], int]:
    """Scan a seeded shuffle of the reviews until every aspect has n hits (or max_scan)."""
    usable = reviews.dropna(subset=["comments"])
    usable = usable[usable["comments"].str.split().str.len() >= min_words]
    shuffled = usable.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    found: dict[str, list[Example]] = {a: [] for a in patterns}
    scanned = 0
    for start in range(0, min(len(shuffled), max_scan), chunk_size):
        chunk = shuffled.iloc[start : start + chunk_size]
        norm = chunk["comments"].map(normalize)
        for aspect, pat in patterns.items():
            need = n - len(found[aspect])
            if need <= 0:
                continue
            for review_id, text, nt in zip(
                chunk["review_id"], chunk["comments"], norm, strict=True
            ):
                hints = pat.findall(nt)
                if hints:
                    found[aspect].append((int(review_id), text, sorted(set(hints))))
                    if len(found[aspect]) >= n:
                        break
        scanned = min(start + chunk_size, len(shuffled))
        if all(len(v) >= n for v in found.values()):
            break
    return found, scanned


def render(found: dict[str, list[Example]], n: int, scanned: int, max_chars: int = 600) -> str:
    """Plain-text report: one section per aspect in schema order."""
    lines = [f"Scanned {scanned:,} reviews (seeded shuffle). Hints are keywords, not labels.", ""]
    for aspect in ASPECTS:
        if aspect not in found:
            continue
        lines.append(f"## {aspect}  ({len(found[aspect])}/{n} found)")
        if not found[aspect]:
            lines.append("(no matches in scanned reviews)")
        for i, (review_id, text, hints) in enumerate(found[aspect], start=1):
            flat = " ".join(text.split())
            if len(flat) > max_chars:
                flat = flat[: max_chars - 1] + "…"
            lines.append(f"{i}. [review_id={review_id}] hints={hints}")
            lines.append(f"   {flat}")
        lines.append("")
    return "\n".join(lines)


def _read_input(path: Path) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(
            "SELECT review_id, comments FROM read_parquet(?)", [path.as_posix()]
        ).df()
    finally:
        con.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print example reviews per aspect.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--keywords", type=Path, default=Path("configs/aspect_keywords.yaml"))
    parser.add_argument("--input", type=Path, help="Parquet with review_id, comments.")
    parser.add_argument("--aspect", choices=ASPECTS, help="Only this aspect.")
    parser.add_argument("-n", type=int, default=10, help="Examples per aspect.")
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--max-scan", type=int, default=500_000)
    args = parser.parse_args(argv)

    # Reviews contain emoji and accents; avoid UnicodeEncodeError on Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    config = load_config(args.config)
    keywords = load_keywords(args.keywords)
    if args.aspect:
        keywords = {args.aspect: keywords[args.aspect]}
    patterns = {a: compile_pattern(w) for a, w in keywords.items()}

    reviews = _read_input(args.input) if args.input else load_reviews(config)
    found, scanned = find_examples(
        reviews,
        patterns,
        n=args.n,
        seed=config.seed,
        min_words=args.min_words,
        max_scan=args.max_scan,
    )
    print(render(found, args.n, scanned))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
