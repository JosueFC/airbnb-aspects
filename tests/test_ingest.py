import datetime as dt
import gzip
import logging
from pathlib import Path

import pandas as pd
import pytest

from aspects import ingest
from aspects.ingest import CityConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CONFIG = REPO_ROOT / "tests" / "fixtures" / "config.yaml"
FIXTURE_RAW = REPO_ROOT / "tests" / "fixtures" / "raw"


@pytest.fixture
def config() -> CityConfig:
    return CityConfig(
        city="fixture_city", raw_dir=FIXTURE_RAW, processed_dir=REPO_ROOT / "unused", seed=42
    )


def test_load_reviews_columns_and_types(config: CityConfig) -> None:
    df = ingest.load_reviews(config)
    assert list(df.columns) == ["listing_id", "review_id", "date", "comments"]
    assert len(df) == 20
    assert df["review_id"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_reviewer_columns_dropped(config: CityConfig) -> None:
    df = ingest.load_reviews(config)
    assert "reviewer_id" not in df.columns
    assert "reviewer_name" not in df.columns
    assert not df.astype(str).apply(lambda col: col.str.contains("Test Person")).any().any()


def test_comments_stripped_and_multiline_preserved(config: CityConfig) -> None:
    df = ingest.load_reviews(config).set_index("review_id")
    assert (
        df.loc[9006, "comments"]
        == 'Line one of the review\nline two with a "quoted" word, and a comma.'
    )
    assert df.loc[9007, "comments"] == "Padded comment with spaces."


def test_summarize_counts_null_and_empty(config: CityConfig) -> None:
    stats = ingest.summarize_reviews(ingest.load_reviews(config))
    assert stats.n_rows == 20
    assert stats.n_listings == 5
    assert stats.n_null_or_empty_comments == 2
    assert stats.date_min == dt.date(2024, 1, 10)
    assert stats.date_max is not None and stats.date_max > stats.date_min


def test_load_listings_keeps_only_needed_columns(config: CityConfig) -> None:
    df = ingest.load_listings(config)
    assert list(df.columns) == ingest.LISTING_COLUMNS
    assert len(df) == 5
    assert df["review_scores_rating"].isna().sum() == 1


def test_missing_file_raises(tmp_path: Path) -> None:
    cfg = CityConfig(city="x", raw_dir=tmp_path, processed_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        ingest.load_reviews(cfg)


def test_missing_column_raises(tmp_path: Path) -> None:
    with gzip.open(tmp_path / "reviews.csv.gz", "wt") as fh:
        fh.write("listing_id,id,date\n1,2,2024-01-01\n")
    cfg = CityConfig(city="x", raw_dir=tmp_path, processed_dir=tmp_path)
    with pytest.raises(ValueError, match="comments"):
        ingest.load_reviews(cfg)


def test_cli_on_fixture_config(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    with caplog.at_level(logging.INFO, logger="aspects.ingest"):
        rc = ingest.main(["--config", "tests/fixtures/config.yaml"])
    assert rc == 0
    text = caplog.text
    assert "reviews rows=20" in text
    assert "listings rows=5" in text
    assert "2024-01-10" in text
    assert "null or empty comments: 2" in text
    assert "Test Person" not in text


def test_sql_path_uses_forward_slashes() -> None:
    from pathlib import PureWindowsPath

    p = PureWindowsPath("data\\raw\\mexico_city\\reviews.csv.gz")
    assert ingest._sql_path(p) == "data/raw/mexico_city/reviews.csv.gz"
