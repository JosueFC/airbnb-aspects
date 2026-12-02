"""Language detection and routing for cleaned reviews.

``detect(text)`` returns ``(language, confidence)`` using lingua-language-detector, which is
free and deterministic, restricted to a configurable language list (default en, es, fr, pt,
de, it). ``route(...)`` turns that into one of four routes:

- ``en`` and ``es``: the review is confidently English or Spanish.
- ``other_supported``: confidently one of the other configured languages.
- ``unknown``: low confidence, very short, no letters (emoji-only, digits-only), or a
  language outside the configured list.

Because the detector only knows the configured languages, a review in another language is
forced into the closest configured one, sometimes with high confidence (Danish can come out
as German). Add a language to ``language.languages`` if it matters for a city.

Usage:
    python -m aspects.language --config configs/mexico_city.yaml

Reads ``<processed_dir>/reviews_clean.parquet`` (from ``aspects.preprocess``) and writes
``<processed_dir>/reviews_language.parquet`` with review_id, language, lang_confidence,
n_words and route. Review text is not copied. Resumable: results are saved per chunk.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from tqdm import tqdm

from aspects.ingest import CityConfig, load_config

logger = logging.getLogger(__name__)

INPUT_FILE = "reviews_clean.parquet"
OUTPUT_FILE = "reviews_language.parquet"
PARTS_DIR = "language_parts"

UNDETERMINED = "und"
ROUTES = ("en", "es", "other_supported", "unknown")
# Below this top-confidence the detector has effectively no opinion (for example Russian
# or Korean text when neither is in the language list), so no language is reported.
NOISE_FLOOR = 0.05

Detector = Callable[[str], tuple[str, float]]

_NON_LETTER_RE = re.compile(r"[\d_\W]+")


class LanguageSettings(BaseModel):
    """Settings read from the ``language:`` block of a city config."""

    languages: list[str] = Field(default_factory=lambda: ["en", "es", "fr", "pt", "de", "it"])
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    # Per-language override of min_confidence, e.g. {en: 0.4, es: 0.4}. Short reviews in the
    # main languages score low, while a low-confidence pt/fr/... is often misdetected Spanish.
    min_confidence_by_language: dict[str, float] = Field(default_factory=dict)
    min_words: int = Field(default=2, ge=1)
    chunk_size: int = Field(default=100_000, gt=0)

    @field_validator("min_confidence_by_language")
    @classmethod
    def _override_codes(cls, value: dict[str, float]) -> dict[str, float]:
        out = {k.lower(): float(v) for k, v in value.items()}
        if any(not 0.0 <= v <= 1.0 for v in out.values()):
            raise ValueError("min_confidence_by_language values must be in [0, 1]")
        return out

    def threshold(self, lang: str) -> float:
        """Minimum confidence for ``lang``: its override, else min_confidence."""
        return self.min_confidence_by_language.get(lang, self.min_confidence)

    @field_validator("languages")
    @classmethod
    def _iso_codes(cls, value: list[str]) -> list[str]:
        codes = [v.lower() for v in value]
        if len(codes) < 2:
            raise ValueError("languages needs at least two ISO 639-1 codes")
        if any(len(c) != 2 or not c.isalpha() for c in codes):
            raise ValueError(f"languages must be two-letter ISO 639-1 codes, got {value}")
        return codes


def settings_from_config(config: CityConfig) -> LanguageSettings:
    """Read the optional ``language:`` block of the city config, with defaults."""
    extra = config.model_extra or {}
    return LanguageSettings.model_validate(extra.get("language") or {})


@lru_cache(maxsize=4)
def _detector(languages: tuple[str, ...]) -> Any:
    from lingua import IsoCode639_1, LanguageDetectorBuilder

    try:
        isos = [getattr(IsoCode639_1, code.upper()) for code in languages]
    except AttributeError as err:
        raise ValueError(f"unsupported language code in {list(languages)}: {err}") from err
    return (
        LanguageDetectorBuilder.from_iso_codes_639_1(*isos).with_preloaded_language_models().build()
    )


def letters_only(text: str) -> str:
    """Keep letters (any script) and single spaces: drops emoji, digits and punctuation."""
    return _NON_LETTER_RE.sub(" ", text).strip()


def count_words(text: str) -> int:
    """Number of whitespace-separated tokens that contain a letter (emoji do not count)."""
    return sum(any(c.isalpha() for c in token) for token in text.split())


def detect(text: str, languages: Sequence[str] | None = None) -> tuple[str, float]:
    """(ISO 639-1 code, confidence in [0, 1]) among the configured languages.

    Returns ('und', 0.0) when the text has no letters and ('und', c) when the detector has
    no real opinion (top confidence c below NOISE_FLOOR).
    """
    langs = tuple(code.lower() for code in (languages or LanguageSettings().languages))
    cleaned = letters_only(text)
    if not any(c.isalpha() for c in cleaned):
        return UNDETERMINED, 0.0
    values = _detector(langs).compute_language_confidence_values(cleaned)
    if not values or values[0].value < NOISE_FLOOR:
        return UNDETERMINED, float(values[0].value) if values else 0.0
    top = values[0]
    # Rounded: lingua's float sums can differ in the last digit between identical calls.
    return top.language.iso_code_639_1.name.lower(), round(float(top.value), 6)


def route(
    lang: str,
    confidence: float,
    n_words: int,
    settings: LanguageSettings | None = None,
) -> str:
    """One of en, es, other_supported, unknown.

    unknown when the text is too short, the confidence is low, or the language is 'und' or
    not in the configured list. en and es get their own routes; every other configured
    language is other_supported.
    """
    settings = settings or LanguageSettings()
    if (
        n_words < settings.min_words
        or confidence < settings.threshold(lang)
        or lang not in settings.languages
    ):
        return "unknown"
    if lang in ("en", "es"):
        return lang
    return "other_supported"


def add_language(
    df: pd.DataFrame,
    settings: LanguageSettings | None = None,
    detector: Detector | None = None,
) -> pd.DataFrame:
    """Return a copy of df with language, lang_confidence, n_words and route columns.

    Needs a ``comments`` column. Deterministic and does not modify its input.
    """
    settings = settings or LanguageSettings()
    detect_one = detector or (lambda t: detect(t, settings.languages))
    texts = df["comments"].fillna("")
    results = [detect_one(t) for t in texts]
    out = df.copy()
    out["language"] = [r[0] for r in results]
    out["lang_confidence"] = [float(r[1]) for r in results]
    out["n_words"] = [count_words(t) for t in texts]
    out["route"] = [
        route(lang, conf, n, settings)
        for lang, conf, n in zip(
            out["language"], out["lang_confidence"], out["n_words"], strict=True
        )
    ]
    return out


def route_counts(df: pd.DataFrame) -> str:
    """Plain-text route counts (all four routes, in a fixed order) plus the top languages."""
    n = len(df)
    counts = df["route"].value_counts()
    lines = [f"{n:,} reviews", "", "Routes:"]
    for r in ROUTES:
        c = int(counts.get(r, 0))
        lines.append(f"  {r:<16}{c:>12,}  {c / n:>8.2%}" if n else f"  {r:<16}{0:>12,}")
    lines += ["", "Top detected languages:"]
    for lang, c in df["language"].value_counts().head(8).items():
        lines.append(f"  {lang:<6}{c:>12,}  {c / n:>8.2%}")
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


def _part_is_done(path: Path, expected_ids: list[int], languages: list[str]) -> bool:
    """A part is reusable if it exists, covers exactly the expected IDs, and was made with
    the same settings (checked through a sidecar file)."""
    marker = path.with_suffix(".settings")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        if marker.read_text(encoding="utf-8") != _settings_key(languages):
            return False
        return _read_parquet(path, "review_id")["review_id"].tolist() == expected_ids
    except Exception:  # unreadable or partial file: recompute
        return False


def _settings_key(languages: list[str]) -> str:
    return ",".join(sorted(languages))


def run(
    config: CityConfig,
    settings: LanguageSettings | None = None,
    detector: Detector | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Detect and route the cleaned reviews and write reviews_language.parquet. Resumable.

    Saved chunks hold detection results (language, confidence, n_words). The route is
    recomputed from them on every run, so changing min_confidence or min_words never
    needs a re-detection. Changing the language list does.
    """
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
        if not _part_is_done(p, ids[s : s + settings.chunk_size], settings.languages)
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
            _write_parquet(labelled[["review_id", "language", "lang_confidence", "n_words"]], path)
            path.with_suffix(".settings").write_text(
                _settings_key(settings.languages), encoding="utf-8"
            )
            bar.update(len(chunk))

    if parts_dir.is_dir():  # drop parts left over from an earlier, different chunking
        keep = set(part_paths) | {p.with_suffix(".settings") for p in part_paths}
        for stale in set(parts_dir.glob("part_*")) - keep:
            stale.unlink()

    columns = ["review_id", "language", "lang_confidence", "n_words"]
    result = (
        pd.concat([_read_parquet(p) for p in part_paths], ignore_index=True)
        if part_paths
        else pd.DataFrame(columns=columns)
    )
    result["route"] = [
        route(lang, conf, int(n), settings)
        for lang, conf, n in zip(
            result["language"], result["lang_confidence"], result["n_words"], strict=True
        )
    ]
    final = out_dir / OUTPUT_FILE
    _write_parquet(result, final)
    logger.info("wrote %s (%d rows)", final, len(result))
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect languages and print route counts.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(load_config(args.config))
    print(route_counts(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
