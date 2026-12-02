"""Overall-sentiment baseline: wrap a Hugging Face classifier as ``predict(texts)``.

The baseline gives one overall label per review (negative / neutral / positive), which is
the thing aspect-based extraction is meant to improve on. The CLI scores a random sample of
reviews and writes ``<processed_dir>/baseline_predictions.parquet`` with review_id, label
and score. It is resumable: predictions are saved per chunk and finished chunks are skipped
on a re-run. Only review IDs (never reviewer names or IDs) and predictions are written.

Usage:
    python -m aspects.baseline --config configs/mexico_city.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm

from aspects.ingest import CityConfig, load_config, load_reviews

logger = logging.getLogger(__name__)

PREDICTIONS_FILE = "baseline_predictions.parquet"
PARTS_DIR = "baseline_parts"

# A classifier takes a list of texts and returns one prediction per text, in the format of a
# Hugging Face text-classification pipeline: a dict, or a list holding the top dict.
Classifier = Callable[[list[str]], list[Any]]


class BaselineSettings(BaseModel):
    """Settings read from the ``baseline:`` block of a city config."""

    model_name: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    sample_size: int = Field(default=5000, gt=0)
    batch_size: int = Field(default=32, gt=0)
    chunk_size: int = Field(default=500, gt=0)
    max_length: int = Field(default=256, gt=0)


def settings_from_config(config: CityConfig) -> BaselineSettings:
    """Read the optional ``baseline:`` block of the city config, with defaults."""
    extra = config.model_extra or {}
    return BaselineSettings.model_validate(extra.get("baseline") or {})


@lru_cache(maxsize=2)
def get_classifier(model_name: str, max_length: int) -> Classifier:
    """Load a Hugging Face text-classification model (needs the ``[ml]`` extra)."""
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    logger.info("loading %s on %s", model_name, "cuda" if device == 0 else "cpu")
    pipe = pipeline("text-classification", model=model_name, device=device)

    def classify(texts: list[str]) -> list[Any]:
        return pipe(texts, truncation=True, max_length=max_length, top_k=1, batch_size=len(texts))

    return classify


def _top(prediction: Any) -> tuple[str, float]:
    """Normalise one pipeline output (dict, or list with the top dict) to (label, score)."""
    item = prediction[0] if isinstance(prediction, list) else prediction
    return str(item["label"]).lower(), float(item["score"])


def predict(
    texts: Sequence[str],
    classifier: Classifier | None = None,
    batch_size: int | None = None,
    show_progress: bool = True,
    on_batch: Callable[[int], None] | None = None,
) -> list[tuple[str, float]]:
    """Predict an overall (label, score) for each text, in batches.

    Labels are lower-cased. With no classifier given, the default model from
    ``BaselineSettings`` is loaded.
    """
    settings = BaselineSettings()
    if classifier is None:
        classifier = get_classifier(settings.model_name, settings.max_length)
    size = batch_size or settings.batch_size
    out: list[tuple[str, float]] = []
    with tqdm(total=len(texts), disable=not show_progress, unit="review") as bar:
        for start in range(0, len(texts), size):
            batch = list(texts[start : start + size])
            preds = classifier(batch)
            if len(preds) != len(batch):
                raise ValueError(f"classifier returned {len(preds)} results for {len(batch)} texts")
            out.extend(_top(p) for p in preds)
            bar.update(len(batch))
            if on_batch is not None:
                on_batch(len(batch))
    return out


def sample_reviews(reviews: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    """Random sample of reviews with non-empty comments (deterministic given the seed)."""
    usable = reviews.dropna(subset=["comments"])
    usable = usable[usable["comments"].str.len() > 0]
    n = min(sample_size, len(usable))
    return usable.sample(n=n, random_state=seed)[["review_id", "comments"]].reset_index(drop=True)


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


def _read_parquet(path: Path) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()
    finally:
        con.close()


def _part_is_done(path: Path, expected_ids: list[int]) -> bool:
    """A part is reusable only if it exists and covers exactly the expected review IDs."""
    if not path.is_file():
        return False
    try:
        return _read_parquet(path)["review_id"].tolist() == expected_ids
    except Exception:  # unreadable or partial file: recompute
        return False


def run_baseline(
    config: CityConfig,
    settings: BaselineSettings | None = None,
    classifier: Classifier | None = None,
    show_progress: bool = True,
) -> Path:
    """Score a random sample and write baseline_predictions.parquet. Resumable."""
    settings = settings or settings_from_config(config)
    sample = sample_reviews(load_reviews(config), settings.sample_size, config.seed)
    ids = sample["review_id"].tolist()
    texts = sample["comments"].tolist()

    out_dir = Path(config.processed_dir)
    parts_dir = out_dir / PARTS_DIR
    starts = list(range(0, len(ids), settings.chunk_size))
    part_paths = [parts_dir / f"part_{i:05d}.parquet" for i in range(len(starts))]

    todo = [
        (path, s)
        for path, s in zip(part_paths, starts, strict=True)
        if not _part_is_done(path, ids[s : s + settings.chunk_size])
    ]
    logger.info(
        "sample=%d chunks=%d done=%d to_do=%d",
        len(ids),
        len(starts),
        len(starts) - len(todo),
        len(todo),
    )

    if todo:
        clf = classifier or get_classifier(settings.model_name, settings.max_length)
        with tqdm(
            total=sum(len(ids[s : s + settings.chunk_size]) for _, s in todo),
            disable=not show_progress,
            unit="review",
        ) as bar:
            for path, s in todo:
                chunk_ids = ids[s : s + settings.chunk_size]
                preds = predict(
                    texts[s : s + settings.chunk_size],
                    clf,
                    batch_size=settings.batch_size,
                    show_progress=False,
                    on_batch=bar.update,
                )
                part = pd.DataFrame(
                    {
                        "review_id": chunk_ids,
                        "label": [p[0] for p in preds],
                        "score": [p[1] for p in preds],
                    }
                )
                _write_parquet(part, path)

    # Drop stale parts left over from an earlier, larger sample.
    if parts_dir.is_dir():
        for stale in set(parts_dir.glob("part_*.parquet")) - set(part_paths):
            stale.unlink()

    result = pd.concat([_read_parquet(p) for p in part_paths], ignore_index=True)
    final = out_dir / PREDICTIONS_FILE
    _write_parquet(result, final)
    logger.info("wrote %s (%d rows)", final, len(result))
    return final


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a review sample with the baseline model.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, help="Override baseline.sample_size.")
    parser.add_argument("--batch-size", type=int, help="Override baseline.batch_size.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    settings = settings_from_config(config)
    if args.sample_size:
        settings = settings.model_copy(update={"sample_size": args.sample_size})
    if args.batch_size:
        settings = settings.model_copy(update={"batch_size": args.batch_size})
    run_baseline(config, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
