"""Language detection and routing for cleaned reviews.

Each review gets a detected language, a confidence, and a route: ``es``, ``en`` or ``other``.
Which languages get their own route comes from the city config (``language.primary``), so
the same code serves Mexico City (es and en) and New Orleans with a different config.

Detection uses py3langid (free, deterministic, pure Python). Texts are reduced to letters
first, so emoji, digits and punctuation do not confuse it. Mixed-language reviews get their
dominant language. Short texts often get a low confidence even when the language is right,
so the route is never changed by confidence: a ``low_confidence`` flag is stored instead.
Close relatives that the detector confuses with a primary language (gl or an for short,
informal Spanish) can be routed with ``language.route_aliases`` in the config.

Usage:
    python -m aspects.language --config configs/mexico_city.yaml

Reads ``<processed_dir>/reviews_clean.parquet`` (from ``aspects.preprocess``) and writes
``<processed_dir>/reviews_language.parquet`` with review_id, language, lang_confidence,
low_confidence and route. Review text is not copied. Resumable: results are saved per chunk.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm

from aspects.ingest import CityConfig, load_config

logger = logging.getLogger(__name__)

INPUT_FILE = "reviews_clean.parquet"
OUTPUT_FILE = "reviews_language.parquet"
PARTS_DIR = "language_parts"
UNDETERMINED = "und"
OTHER = "other"

Detector = Callable[[str], tuple[str, float]]

_NON_LETTER_RE = re.compile(r"[\d_\W]+")


class LanguageSettings(BaseModel):
    """Settings read from the ``language:`` block of a city config."""

    primary: list[str] = Field(default_factory=lambda: ["es", "en"])
    # Detected language -> language whose route it should take, for close relatives the
    # detector confuses with a primary language (for example gl and an for short Spanish).
    # The stored ``language`` column still shows what the detector said.
    route_aliases: dict[str, str] = Field(default_factory=dict)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    min_letters: int = Field(default=3, ge=1)
    chunk_size: int = Field(default=100_000, gt=0)


def settings_from_config(config: CityConfig) -> LanguageSettings:
    """Read the optional ``language:`` block of the city config, with defaults."""
    extra = config.model_extra or {}
    return LanguageSettings.model_validate(extra.get("language") or {})


@lru_cache(maxsize=1)
def _identifier() -> Any:
    from py3langid import langid

    path = Path(langid.MODEL_DIR) / langid.MODEL_FILE
    return langid.LanguageIdentifier.from_modelpath(path, norm_probs=True)


def letters_only(text: str) -> str:
    """Keep letters (any script) and single spaces: drops emoji, digits and punctuation."""
    return _NON_LETTER_RE.sub(" ", text).strip()


def detect_language(text: str, min_letters: int = 3) -> tuple[str, float]:
    """(ISO 639-1 code, probability in [0, 1]); ('und', 0.0) when there are too few letters."""
    cleaned = letters_only(text)
    if sum(c.isalpha() for c in cleaned) < min_letters:
        return UNDETERMINED, 0.0
    lang, prob = _identifier().classify(cleaned)
    return str(lang), float(prob)


def route_for(
    language: str, primary: Sequence[str], aliases: Mapping[str, str] | None = None
) -> str:
    """The route for a detected language.

    The language itself if it has its own route, after applying ``aliases``; otherwise 'other'.
    """
    target = (aliases or {}).get(language, language)
    return target if target in primary else OTHER


def add_language(
    df: pd.DataFrame,
    settings: LanguageSettings | None = None,
    detector: Detector | None = None,
) -> pd.DataFrame:
    """Return a copy of df with language, lang_confidence, low_confidence and route columns.

    Needs a ``comments`` column. Deterministic and does not modify its input.
    """
    settings = settings or LanguageSettings()
    detect = detector or (lambda t: detect_language(t, settings.min_letters))
    results = [detect(t) for t in df["comments"].fillna("")]
    out = df.copy()
    out["language"] = [r[0] for r in results]
    out["lang_confidence"] = [float(r[1]) for r in results]
    out["low_confidence"] = out["lang_confidence"] < settings.min_confidence
    out["route"] = [
        route_for(lang, settings.primary, settings.route_aliases) for lang in out["language"]
    ]
    return out


def summarize(df: pd.DataFrame, top_n: int = 10) -> str:
    """Plain-text report: top languages, route shares and the low-confidence share."""
    n = len(df)
    lines = [f"{n:,} reviews", "", "Top languages:"]
    for lang, count in df["language"].value_counts().head(top_n).items():
        lines.append(f"  {lang:<6}{count:>12,}  {count / n:>8.2%}")
    lines += ["", "Routes:"]
    for route, count in df["route"].value_counts().items():
        lines.append(f"  {route:<6}{count:>12,}  {count / n:>8.2%}")
    low = int(df["low_confidence"].sum())
    lines += ["", f"Low confidence: {low:,} ({low / n:.2%})"]
    return "\n".join(lines)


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


def _read_parquet(path: Path, columns: str = "*") -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(f"SELECT {columns} FROM read_parquet(?)", [path.as_posix()]).df()
    finally:
        con.close()


def _part_is_done(path: Path, expected_ids: list[int]) -> bool:
    if not path.is_file():
        return False
    try:
        return _read_parquet(path, "review_id")["review_id"].tolist() == expected_ids
    except Exception:  # unreadable or partial file: recompute
        return False


def run(
    config: CityConfig,
    settings: LanguageSettings | None = None,
    detector: Detector | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Detect languages for the cleaned reviews and write reviews_language.parquet. Resumable."""
    settings = settings or settings_from_config(config)
    out_dir = Path(config.processed_dir)
    source = out_dir / INPUT_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing {source}. Run `python -m aspects.preprocess --config ...` first."
        )
    clean = _read_parquet(source, "review_id, comments")
    ids = clean["review_id"].tolist()

    parts_dir = out_dir / PARTS_DIR
    starts = list(range(0, len(clean), settings.chunk_size))
    part_paths = [parts_dir / f"part_{i:05d}.parquet" for i in range(len(starts))]
    todo = [
        (p, s)
        for p, s in zip(part_paths, starts, strict=True)
        if not _part_is_done(p, ids[s : s + settings.chunk_size])
    ]
    logger.info(
        "reviews=%d chunks=%d done=%d to_do=%d",
        len(clean),
        len(starts),
        len(starts) - len(todo),
        len(todo),
    )

    with tqdm(
        total=sum(len(ids[s : s + settings.chunk_size]) for _, s in todo),
        disable=not show_progress,
        unit="review",
    ) as bar:
        for path, s in todo:
            chunk = clean.iloc[s : s + settings.chunk_size]
            labelled = add_language(chunk, settings, detector)
            _write_parquet(
                labelled[["review_id", "language", "lang_confidence", "low_confidence", "route"]],
                path,
            )
            bar.update(len(chunk))

    if parts_dir.is_dir():  # drop parts left over from an earlier, different chunking
        for stale in set(parts_dir.glob("part_*.parquet")) - set(part_paths):
            stale.unlink()

    result = (
        pd.concat([_read_parquet(p) for p in part_paths], ignore_index=True)
        if part_paths
        else pd.DataFrame(
            columns=["review_id", "language", "lang_confidence", "low_confidence", "route"]
        )
    )
    final = out_dir / OUTPUT_FILE
    _write_parquet(result, final)
    logger.info("wrote %s (%d rows)", final, len(result))
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect languages and route cleaned reviews.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(load_config(args.config))
    print(summarize(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
