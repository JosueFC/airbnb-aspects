from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pytest

from aspects import baseline
from aspects.baseline import BaselineSettings
from aspects.ingest import CityConfig, load_reviews

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_RAW = REPO_ROOT / "tests" / "fixtures" / "raw"  # 20 reviews, 2 null/empty


class FakeClassifier:
    """Stands in for a Hugging Face pipeline and records the batches it receives."""

    def __init__(self, nested: bool = True) -> None:
        self.batches: list[list[str]] = []
        self.nested = nested

    def __call__(self, texts: list[str]) -> list[Any]:
        self.batches.append(list(texts))
        out = []
        for t in texts:
            item = {"label": "Negative" if "wifi" in t.lower() else "Positive", "score": 0.9}
            out.append([item] if self.nested else item)
        return out

    @property
    def n_texts(self) -> int:
        return sum(len(b) for b in self.batches)


@pytest.fixture
def config(tmp_path: Path) -> CityConfig:
    return CityConfig(
        city="fixture_city", raw_dir=FIXTURE_RAW, processed_dir=tmp_path / "processed", seed=42
    )


def _read(path: Path) -> pd.DataFrame:
    return duckdb.connect().execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()


def test_predict_batches_and_lowercases() -> None:
    clf = FakeClassifier()
    out = baseline.predict(["a", "wifi bad", "b", "c", "d"], clf, batch_size=2, show_progress=False)
    assert out == [
        ("positive", 0.9),
        ("negative", 0.9),
        ("positive", 0.9),
        ("positive", 0.9),
        ("positive", 0.9),
    ]
    assert [len(b) for b in clf.batches] == [2, 2, 1]


def test_predict_accepts_plain_dict_output() -> None:
    out = baseline.predict(["x"], FakeClassifier(nested=False), show_progress=False)
    assert out == [("positive", 0.9)]


def test_predict_empty_input() -> None:
    clf = FakeClassifier()
    assert baseline.predict([], clf, show_progress=False) == []
    assert clf.batches == []


def test_predict_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="results"):
        baseline.predict(
            ["a", "b"], lambda texts: [{"label": "x", "score": 1.0}], show_progress=False
        )


def test_settings_defaults_and_config_block(config: CityConfig) -> None:
    assert baseline.settings_from_config(config) == BaselineSettings()
    cfg = CityConfig(
        city="x",
        raw_dir=FIXTURE_RAW,
        processed_dir=FIXTURE_RAW,
        baseline={"model_name": "some/model", "sample_size": 7},
    )
    s = baseline.settings_from_config(cfg)
    assert s.model_name == "some/model" and s.sample_size == 7 and s.batch_size == 32


def test_sample_is_deterministic_and_skips_empty(config: CityConfig) -> None:
    reviews = load_reviews(config)
    a = baseline.sample_reviews(reviews, 10, seed=42)
    b = baseline.sample_reviews(reviews, 10, seed=42)
    c = baseline.sample_reviews(reviews, 10, seed=7)
    assert a.equals(b)
    assert len(a) == 10
    assert not a["comments"].isna().any() and (a["comments"].str.len() > 0).all()
    assert a["review_id"].tolist() != c["review_id"].tolist()
    assert len(baseline.sample_reviews(reviews, 5000, seed=42)) == 18  # 20 minus 2 empty


def test_run_writes_parquet_with_expected_columns(config: CityConfig) -> None:
    clf = FakeClassifier()
    settings = BaselineSettings(sample_size=12, batch_size=4, chunk_size=5)
    out = baseline.run_baseline(config, settings, clf, show_progress=False)
    assert out == Path(config.processed_dir) / "baseline_predictions.parquet"
    df = _read(out)
    assert list(df.columns) == ["review_id", "label", "score"]
    assert len(df) == 12 and df["review_id"].is_unique
    assert set(df["label"]) <= {"positive", "negative"}
    assert clf.n_texts == 12


def test_rerun_skips_finished_chunks(config: CityConfig) -> None:
    settings = BaselineSettings(sample_size=12, batch_size=4, chunk_size=5)
    baseline.run_baseline(config, settings, FakeClassifier(), show_progress=False)
    second = FakeClassifier()
    baseline.run_baseline(config, settings, second, show_progress=False)
    assert second.n_texts == 0


def test_resume_recomputes_only_missing_chunk(config: CityConfig) -> None:
    settings = BaselineSettings(sample_size=12, batch_size=4, chunk_size=5)
    out = baseline.run_baseline(config, settings, FakeClassifier(), show_progress=False)
    first = _read(out)
    parts = sorted((Path(config.processed_dir) / "baseline_parts").glob("part_*.parquet"))
    assert len(parts) == 3
    parts[1].unlink()  # simulate an interrupted run
    resumed = FakeClassifier()
    out = baseline.run_baseline(config, settings, resumed, show_progress=False)
    assert resumed.n_texts == 5
    assert _read(out).equals(first)


def test_changed_sample_invalidates_parts(config: CityConfig) -> None:
    small = BaselineSettings(sample_size=12, batch_size=4, chunk_size=5)
    baseline.run_baseline(config, small, FakeClassifier(), show_progress=False)
    smaller = BaselineSettings(sample_size=6, batch_size=4, chunk_size=5)
    clf = FakeClassifier()
    out = baseline.run_baseline(config, smaller, clf, show_progress=False)
    assert len(_read(out)) == 6
    assert len(list((Path(config.processed_dir) / "baseline_parts").glob("part_*"))) == 2


def test_cli_with_mocked_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"city: cli_city\nraw_dir: '{FIXTURE_RAW.as_posix()}'\n"
        f"processed_dir: '{(tmp_path / 'out').as_posix()}'\nseed: 42\n"
        "baseline:\n  sample_size: 8\n  batch_size: 3\n  chunk_size: 4\n",
        encoding="utf-8",
    )
    clf = FakeClassifier()
    monkeypatch.setattr(baseline, "get_classifier", lambda *_a, **_k: clf)
    assert baseline.main(["--config", str(cfg_path)]) == 0
    df = _read(tmp_path / "out" / "baseline_predictions.parquet")
    assert len(df) == 8
    assert list(df.columns) == ["review_id", "label", "score"]
    assert "Test Person" not in df.to_string()
